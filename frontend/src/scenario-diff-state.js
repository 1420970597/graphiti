export const SCENARIO_DIFF_VERSION_OPTION_LIMIT = 200

function parseScenarioVersion(value) {
  if (typeof value === 'number') {
    return Number.isSafeInteger(value) && value >= 1 ? value : null
  }
  if (typeof value === 'string' && /^[1-9]\d*$/.test(value)) {
    const parsed = Number(value)
    return Number.isSafeInteger(parsed) ? parsed : null
  }
  return null
}

function optionFor(version) {
  return { value: String(version), label: `v${version}` }
}

export function scenarioDiffVersionOptions({
  fromVersion,
  toVersion,
  limit = SCENARIO_DIFF_VERSION_OPTION_LIMIT,
} = {}) {
  const maxOptions = Number.isSafeInteger(limit) && limit > 0
    ? limit
    : SCENARIO_DIFF_VERSION_OPTION_LIMIT
  const from = parseScenarioVersion(fromVersion)
  const to = parseScenarioVersion(toVersion)
  if (from === null || to === null || to < 2 || from >= to) {
    return {
      status: 'unavailable',
      fromVersion: from,
      toVersion: to,
      options: [],
      totalOptionCount: 0,
      truncated: false,
      omittedOptionCount: 0,
      message: '版本信息无效，无法选择基准版本。',
    }
  }
  const totalOptionCount = to - 1
  if (totalOptionCount <= maxOptions) {
    const options = []
    for (let version = 1; version < to; version += 1) options.push(optionFor(version))
    return {
      status: 'ready',
      fromVersion: from,
      toVersion: to,
      options,
      totalOptionCount,
      truncated: false,
      omittedOptionCount: 0,
      message: '',
    }
  }

  const options = []
  const selectedOutsideRecent = from < to - maxOptions
  const recentStart = selectedOutsideRecent
    ? Math.max(1, to - (maxOptions - 1))
    : Math.max(1, to - maxOptions)
  if (selectedOutsideRecent) options.push(optionFor(from))
  for (let version = recentStart; version < to; version += 1) options.push(optionFor(version))
  const omittedOptionCount = totalOptionCount - options.length
  const recentCount = options.length - (selectedOutsideRecent ? 1 : 0)
  return {
    status: 'truncated',
    fromVersion: from,
    toVersion: to,
    options,
    totalOptionCount,
    truncated: true,
    omittedOptionCount,
    message: `共 ${totalOptionCount} 个可选版本，超过 ${maxOptions} 个展示上限；仅列出最近 ${recentCount} 个版本${selectedOutsideRecent ? `及当前选中的 v${from}` : ''}，其余 ${omittedOptionCount} 个版本未列出。`,
  }
}
