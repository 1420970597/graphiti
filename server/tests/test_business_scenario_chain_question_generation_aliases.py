from __future__ import annotations

import graph_service.business.chain_scenario_question_generation as chain_scenario_alias
import graph_service.business.chain_scenario_question_generation_router as chain_router_alias
import graph_service.business.chain_scenario_questions as chain_questions_alias
import graph_service.business.combination_question_generation as combination_alias
import graph_service.business.combination_question_generation_router as combination_router_alias
import graph_service.business.question_generation_combinations as question_combinations_alias
import graph_service.business.question_generation_router_alias as question_router_alias
import graph_service.business.scenario_chain_question_generation as main_service
import graph_service.business.scenario_chain_question_generation_router as main_router
import graph_service.business.scenario_chain_questions as scenario_chain_questions_alias

SERVICE_ALIASES = (
    chain_scenario_alias,
    chain_questions_alias,
    combination_alias,
    question_combinations_alias,
    scenario_chain_questions_alias,
)
ROUTER_ALIASES = (
    chain_router_alias,
    combination_router_alias,
    question_router_alias,
)


def test_service_alias_modules_explicitly_reexport_public_api() -> None:
    for module in SERVICE_ALIASES:
        assert module.QuestionGenerationResult is main_service.QuestionGenerationResult
        assert module.QuestionGenerationStatus is main_service.QuestionGenerationStatus
        assert module.QuestionReviewStatus is main_service.QuestionReviewStatus
        assert module.generate_question_for_pair is main_service.generate_question_for_pair
        assert module.generate_questions_for_plan is main_service.generate_questions_for_plan
        assert module.generate_question_plan_report is main_service.generate_question_plan_report
        assert module.review_question_generation is main_service.review_question_generation
        assert module.get_question_generation is main_service.get_question_generation
        assert (
            module.get_question_generation_by_pair is main_service.get_question_generation_by_pair
        )
        assert module.list_question_generations is main_service.list_question_generations
        assert module.validate_generated_question is main_service.validate_generated_question
        assert module.stable_question_generation_id is main_service.stable_question_generation_id
        assert (
            module.question_generation_export_eligible
            is main_service.question_generation_export_eligible
        )


def test_router_alias_modules_explicitly_reexport_router_and_endpoints() -> None:
    for module in ROUTER_ALIASES:
        assert module.router is main_router.router
        assert module.generate_questions_endpoint is main_router.generate_questions_endpoint
        assert (
            module.get_question_generation_endpoint is main_router.get_question_generation_endpoint
        )
        assert (
            module.list_question_generations_endpoint
            is main_router.list_question_generations_endpoint
        )
        assert (
            module.get_pair_question_generation_endpoint
            is main_router.get_pair_question_generation_endpoint
        )
        assert (
            module.review_question_generation_endpoint
            is main_router.review_question_generation_endpoint
        )
