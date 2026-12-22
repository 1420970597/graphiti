import json
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import pytest


def _unpack_package(content: bytes, case_dir: Path) -> tuple[str, str, dict, list[dict]]:
    with ZipFile(BytesIO(content)) as archive:
        names = archive.namelist()
        assert len(names) == 2 and 'dataset_info.json' in names
        assert all(not info.is_dir() for info in archive.infolist())
        info_bytes = archive.read('dataset_info.json')
        dataset_info = json.loads(info_bytes)
        assert isinstance(dataset_info, dict) and len(dataset_info) == 1
        dataset_name, config = next(iter(dataset_info.items()))
        file_name = config['file_name']
        assert file_name in {'data.json', 'data.jsonl'}
        assert set(names) == {'dataset_info.json', file_name}
        data_bytes = archive.read(file_name)
    case_dir.mkdir(parents=True, exist_ok=False)
    (case_dir / 'dataset_info.json').write_bytes(info_bytes)
    (case_dir / file_name).write_bytes(data_bytes)
    if file_name == 'data.jsonl':
        records = [json.loads(line) for line in data_bytes.decode().split('\n') if line]
    else:
        records = json.loads(data_bytes)
    assert isinstance(records, list) and len(records) == 2
    assert all(isinstance(record, dict) for record in records)
    return dataset_name, file_name, dataset_info, records


def _decode_labels(tokenizer, labels: list[int]) -> str:
    return tokenizer.decode([token for token in labels if token != -100], skip_special_tokens=False)


@pytest.mark.integration
@pytest.mark.parametrize('kind', ['sft', 'dpo'])
@pytest.mark.parametrize('include_think', [True, False])
def test_llamafactory_reader_and_tokenization(
    tmp_path: Path, kind: str, include_think: bool
) -> None:
    for module_name in ('llamafactory', 'transformers', 'tokenizers', 'datasets'):
        pytest.importorskip(module_name)

    from llamafactory.data import get_dataset, get_template_and_fix_tokenizer
    from llamafactory.data.loader import _get_merged_dataset
    from llamafactory.data.parser import get_dataset_list
    from llamafactory.hparams.data_args import DataArguments
    from llamafactory.hparams.model_args import ModelArguments
    from test_datasets import _dpo_sample, _sample
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast, Seq2SeqTrainingArguments

    import business_core.datasets as core

    sentinels = [f'META_{kind}_{include_think}_{i}' for i in (1, 2)]
    mixed_values = ('00042', 424242)
    ignored = {'metadata', 'metadata_json'}
    dpo_metadata = _dpo_sample().metadata if kind == 'dpo' else {}
    sample_ids = [f'{kind}-{include_think}-{i}' for i in (0, 1)]

    def meta(i: int) -> dict[str, object]:
        return {**dpo_metadata, 'mixed': mixed_values[i], 'meta_only': sentinels[i]}

    if kind == 'sft':
        rows = (
            ('编号 0007？', '思考 001。', '答 0042。', '指令 0007。', '态势 42。'),
            ('编号 009？', '思考 002。', '答 0099。', '', ''),
        )
        samples = [_sample(sample_id=ids, metadata=meta(i)) for i, ids in enumerate(sample_ids)]
        for sample, (q, t, a, inst, ctx) in zip(samples, rows, strict=True):
            sample.question, sample.think, sample.answer = q, t, a
            sample.instruction, sample.scenario_context = inst, ctx
        exporter, logical_exporter = core.LlamaFactorySftExporter, core.SftAlpacaExporter
        reader, stage, expected_ranking = core.read_llamafactory_sft_zip, 'sft', False
        expected_columns = {'prompt': 'instruction', 'query': 'input', 'response': 'output'}
        training_fields = ['instruction', 'input', 'output']
    else:
        rows = (('系统 0007。', '编号 0007？', '态势 42。'), ('', '编号 009？', ''))
        samples = [_dpo_sample(sample_id=ids, metadata=meta(i)) for i, ids in enumerate(sample_ids)]
        for sample, (inst, q, ctx) in zip(samples, rows, strict=True):
            sample.instruction, sample.question, sample.scenario_context = inst, q, ctx
        exporter, logical_exporter = core.LlamaFactoryDpoExporter, core.DpoExporter
        reader, stage, expected_ranking = core.read_llamafactory_dpo_zip, 'rm', True
        expected_columns = {name: name for name in ('prompt', 'chosen', 'rejected', 'system')}
        training_fields = ['prompt', 'chosen', 'rejected']

    logical = logical_exporter.to_records(samples, include_think=include_think)
    exported = exporter.to_zip_bytes(samples, include_think=include_think)
    dataset_dir = tmp_path / 'dataset'
    dataset_name, file_name, dataset_info, raw_records = _unpack_package(exported, dataset_dir)
    expected_config = {'file_name': file_name, 'columns': expected_columns}
    if kind == 'dpo':
        expected_config['ranking'] = True
    assert dataset_name == f'graphiti_{kind}'
    assert dataset_info == {dataset_name: expected_config}
    assert len(logical) == len(raw_records) == 2

    read_back = reader(exported)
    assert read_back == logical
    mixed = [record['metadata']['mixed'] for record in read_back]
    assert mixed == list(mixed_values) and isinstance(mixed[0], str) and isinstance(mixed[1], int)
    assert not isinstance(mixed[1], bool)
    assert [record['metadata']['meta_only'] for record in read_back] == sentinels

    model_args = ModelArguments(model_name_or_path='synthetic/no-model-loaded')
    dataset_dir_str = str(dataset_dir)
    dataset_id = dataset_name

    def data_args() -> DataArguments:
        return DataArguments(dataset=dataset_id, dataset_dir=dataset_dir_str, overwrite_cache=True)

    def training_args(label: str) -> Seq2SeqTrainingArguments:
        return Seq2SeqTrainingArguments(output_dir=label, use_cpu=True, report_to=[])

    attrs = get_dataset_list([dataset_name], dataset_dir_str)
    assert len(attrs) == 1 and attrs[0].load_from == 'file'
    assert attrs[0].dataset_name == file_name and attrs[0].formatting == 'alpaca'
    assert attrs[0].ranking is expected_ranking

    aligned = _get_merged_dataset(
        [dataset_name], model_args, data_args(), training_args(str(tmp_path / 'align')), stage=stage
    )
    assert len(aligned) == 2 and not ignored & set(aligned.column_names)
    for row, raw in zip(aligned, raw_records, strict=True):
        assert all(s not in json.dumps(dict(row), ensure_ascii=False) for s in sentinels)
        if kind == 'sft':
            prompt = f'{raw["instruction"]}\n{raw["input"]}'
            assert row['_prompt'] == [{'role': 'user', 'content': prompt}]
            assert row['_response'] == [{'role': 'assistant', 'content': raw['output']}]
            assert row['_system'] == ''
        else:
            assert row['_prompt'] == [{'role': 'user', 'content': raw['prompt']}]
            assert row['_response'] == [
                {'role': 'assistant', 'content': raw['chosen']},
                {'role': 'assistant', 'content': raw['rejected']},
            ]
            assert raw['chosen'] != raw['rejected'] and row['_system'] == raw['system']

    corpus = [
        v for r in raw_records for k, v in r.items() if k not in ignored and isinstance(v, str)
    ]
    byte_level = pre_tokenizers.ByteLevel
    raw_tokenizer = Tokenizer(models.BPE(unk_token='<unk>'))
    raw_tokenizer.pre_tokenizer = byte_level(add_prefix_space=False)
    raw_tokenizer.decoder = decoders.ByteLevel()
    specials = ['<unk>', '<pad>', '<bos>', '<eos>']
    trainer = trainers.BpeTrainer(
        vocab_size=512, special_tokens=specials, initial_alphabet=byte_level.alphabet()
    )
    raw_tokenizer.train_from_iterator(corpus, trainer=trainer)
    tokenizer_kwargs = dict(
        unk_token='<unk>', pad_token='<pad>', bos_token='<bos>', eos_token='<eos>'
    )
    local_tokenizer = PreTrainedTokenizerFast(tokenizer_object=raw_tokenizer, **tokenizer_kwargs)
    local_tokenizer.save_pretrained(str(tmp_path / 'tokenizer'))
    tokenizer = PreTrainedTokenizerFast.from_pretrained(
        str(tmp_path / 'tokenizer'), local_files_only=True
    )

    pre_data_args = data_args()
    pre_data_args.template = 'alpaca'
    template = get_template_and_fix_tokenizer(tokenizer, pre_data_args)
    pre_args = training_args('preprocess')
    module = get_dataset(template, model_args, pre_data_args, pre_args, stage, tokenizer)
    train_dataset = module['train_dataset']
    assert len(train_dataset) == 2 and not ignored & set(train_dataset.column_names)

    if kind == 'sft':
        for row, raw in zip(train_dataset, raw_records, strict=True):
            input_text = tokenizer.decode(row['input_ids'], skip_special_tokens=False)
            label_text = _decode_labels(tokenizer, row['labels'])
            assert raw['instruction'] in input_text and raw['input'] in input_text
            assert template.default_system in input_text and raw['output'] in label_text
            assert ('<think>' in input_text) is include_think
            assert ('<think>' in label_text) is include_think
            assert all(s not in input_text and s not in label_text for s in sentinels)
    else:
        for row, raw in zip(train_dataset, raw_records, strict=True):
            chosen_in = tokenizer.decode(row['chosen_input_ids'], skip_special_tokens=False)
            rejected_in = tokenizer.decode(row['rejected_input_ids'], skip_special_tokens=False)
            chosen_labels = _decode_labels(tokenizer, row['chosen_labels'])
            rejected_labels = _decode_labels(tokenizer, row['rejected_labels'])
            texts = (chosen_in, rejected_in, chosen_labels, rejected_labels)
            system = raw['system'] or template.default_system
            assert all(raw['prompt'] in t and system in t for t in (chosen_in, rejected_in))
            assert raw['chosen'] in chosen_in and raw['chosen'] in chosen_labels
            assert raw['rejected'] in rejected_in and raw['rejected'] in rejected_labels
            assert raw['rejected'] not in chosen_in and raw['chosen'] not in rejected_in
            assert raw['rejected'] not in chosen_labels and raw['chosen'] not in rejected_labels
            assert all(('<think>' in text) is include_think for text in texts)
            assert all(s not in text for text in texts for s in sentinels)

    assert file_name == 'data.jsonl'
    expected_keys = {*training_fields, 'metadata_json'} | ({'system'} if kind == 'dpo' else set())
    for raw, record in zip(raw_records, logical, strict=True):
        assert set(raw) == expected_keys and all(raw[k] == record[k] for k in training_fields)
        assert isinstance(raw['metadata_json'], str)
        assert json.loads(raw['metadata_json']) == record['metadata']
        assert kind == 'sft' or raw['system'] == (record['system'] or '')
