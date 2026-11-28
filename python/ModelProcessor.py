import asyncio
import json
import logging
import time
from typing import List, Dict, Any, Optional
from pathlib import Path
import os

from openai import AsyncOpenAI, OpenAI

from QualityEngine import QualityEngine
from TokenMeter import TokenMeter, usage_number


DEFAULT_BASE_URL = "https://api.tf.selcloud.ru/v1"
DEFAULT_MODEL = "qwen3.8-27b"
DOTENV_FILENAMES = (".env", ".env.selectel")


def iter_dotenv_candidates():
    """Yield unique .env/.env.selectel paths from cwd and script dir upward."""
    seen = set()
    for base in (Path.cwd(), Path(__file__).resolve().parent):
        for parent in (base, *base.parents):
            for name in DOTENV_FILENAMES:
                candidate = parent / name
                if candidate not in seen:
                    seen.add(candidate)
                    yield candidate


def load_dotenv_files() -> None:
    """Load .env and .env.selectel (searching cwd/script dir and parents) into os.environ."""
    for dotenv in iter_dotenv_candidates():
        if not dotenv.exists():
            continue
        try:
            with open(dotenv, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith('#') or '=' not in line:
                        continue
                    k, v = line.split('=', 1)
                    k = k.strip(); v = v.strip().strip('"').strip("'")
                    if k and v and k not in os.environ:
                        os.environ[k] = v
        except Exception as e:
            logging.getLogger(__name__).warning(f"Failed to read .env {dotenv}: {e}")


class ModelProcessor:
    def __init__(self, config: Dict[str, Any]):
        self.config = config or {}

        # If api_key not provided in config, attempt to load from .env files
        if not self.config.get('api_key'):
            load_dotenv_files()

        self.api_key = (
            self.config.get("api_key")
            or os.getenv("SELECTEL_API_KEY")
            or os.getenv("ANTHROPIC_API_KEY")
        )
        self.base_url = self.config.get("base_url") or DEFAULT_BASE_URL
        self.model_list = self.config.get("models", [])
        self.max_tokens = self.config.get("max_tokens", 4096)
        self.temperature = self.config.get("temperature", 0.2)
        self.reasoning_effort = self.config.get("reasoning_effort") or "low"

        if not self.api_key:
            raise ValueError(
                "API key not provided: set SELECTEL_API_KEY "
                "(Selectel Token Factory) in config, .env or .env.selectel"
            )
        if not self.model_list:
            raise ValueError("Model list is empty")

        client_kwargs = {"api_key": self.api_key}
        if self.base_url:
            client_kwargs["base_url"] = self.base_url

        self.async_client = AsyncOpenAI(**client_kwargs)
        self.sync_client = OpenAI(**client_kwargs)
        self.logger = logging.getLogger(__name__)
        self.quality_engine = QualityEngine()
        self.token_meter = TokenMeter()

    # ------------------------------------------------------------- token meter

    def token_report(self) -> Dict[str, Any]:
        """Per-scenario token-consumption report (see TokenMeter)."""
        return self.token_meter.report()

    @staticmethod
    def _extract_usage(message) -> Optional[Dict[str, int]]:
        """Pull prompt/completion/total token counts from a completion response."""
        if isinstance(message, dict):
            usage = message.get("usage")
        else:
            usage = getattr(message, "usage", None)
        if usage is None:
            return None
        prompt = usage_number(usage, "prompt_tokens")
        completion = usage_number(usage, "completion_tokens")
        total = usage_number(usage, "total_tokens")
        if not total:
            total = prompt + completion
        return {
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "total_tokens": total,
        }

    def _complete_sync(self, step: str, model: str, messages: List[Dict[str, str]],
                       max_tokens: int, temperature: float):
        """chat.completions.create (sync) with token metering and timing."""
        started = time.perf_counter()
        try:
            message = self.sync_client.chat.completions.create(
                model=model,
                messages=messages,
                **self._chat_kwargs(max_tokens, temperature),
            )
        except Exception as error:
            self.token_meter.record(step, model, None, time.perf_counter() - started,
                                    status=f"error:{type(error).__name__}")
            raise
        self.token_meter.record(step, model, self._extract_usage(message),
                                time.perf_counter() - started)
        return message

    async def _complete_async(self, step: str, model: str, messages: List[Dict[str, str]],
                              max_tokens: int, temperature: float):
        """chat.completions.create (async) with token metering and timing."""
        started = time.perf_counter()
        try:
            message = await self.async_client.chat.completions.create(
                model=model,
                messages=messages,
                **self._chat_kwargs(max_tokens, temperature),
            )
        except Exception as error:
            self.token_meter.record(step, model, None, time.perf_counter() - started,
                                    status=f"error:{type(error).__name__}")
            raise
        self.token_meter.record(step, model, self._extract_usage(message),
                                time.perf_counter() - started)
        return message

    def _extract_message_text(self, message) -> str:
        """Normalize an OpenAI-compatible chat completion response into plain text."""
        if not message:
            return ""
        try:
            # OpenAI-compatible pattern: message.choices[0].message.content
            choices = getattr(message, 'choices', None)
            if choices:
                choice = choices[0]
                chat_message = getattr(choice, 'message', None)
                text = getattr(chat_message, 'content', None)
                # Some reasoning models put text in `reasoning` when content is empty
                if not text:
                    text = getattr(chat_message, 'reasoning', None)
                if text:
                    return text
            if hasattr(message, 'text'):
                return getattr(message, 'text') or ''
            if isinstance(message, dict):
                return message.get('text') or message.get('output') or str(message)
            return str(message)
        except Exception:
            try:
                return str(message)
            except Exception:
                return ""

    def _build_messages(self, prompts: Dict[str, str]) -> List[Dict[str, str]]:
        """Build the OpenAI chat messages list (system + user)."""
        messages = []
        system_text = prompts.get("system")
        if system_text:
            messages.append({"role": "system", "content": system_text})
        messages.append({"role": "user", "content": prompts.get("user", "")})
        return messages

    def _chat_kwargs(self, max_tokens: int, temperature: float) -> Dict[str, Any]:
        """Common keyword arguments for chat.completions.create calls.

        Reasoning models (e.g. qwen3.8-27b) otherwise spend the whole
        max_tokens budget on internal reasoning and return an empty answer,
        so cap the reasoning effort by default.
        """
        kwargs: Dict[str, Any] = {"max_tokens": max_tokens, "temperature": temperature}
        if self.reasoning_effort:
            kwargs["extra_body"] = {"reasoning_effort": self.reasoning_effort}
        return kwargs

    @staticmethod
    def _build_unified_prompt(project_data: str) -> Dict[str, str]:
        """Построение единого промпта (объединение system + user в один контекст)"""
        system_prompt = (
            "You are an expert in Python development, software architecture, and code analysis. "
            "Your task is to analyze the provided project code, identify errors and issues, "
            "and provide recommendations for improvement."
        )

        user_prompt = (
            "Please analyze the following project code, identify all errors and issues, "
            "and provide recommendations for fixes and improvements.\n\n"
            f"PROJECT CODE:\n{project_data}"
        )

        return {
            "system": system_prompt,
            "user": user_prompt
        }

    async def process_with_models_parallel(self, project_data: str) -> Dict[str, Any]:
        """Обработка через несколько моделей параллельно (async)"""
        if not self.model_list:
            raise ValueError("No models specified")

        prompts = self._build_unified_prompt(project_data)

        tasks = [
            self._process_single_model_async(model_name, prompts)
            for model_name in self.model_list
        ]

        try:
            results = await asyncio.gather(*tasks, return_exceptions=True)

            processed_results = []
            for i, result in enumerate(results):
                if isinstance(result, Exception):
                    processed_results.append({
                        "model": self.model_list[i],
                        "response": None,
                        "status": "error",
                        "error": str(result),
                        "error_type": type(result).__name__
                    })
                else:
                    processed_results.append(result)

            mutation_testing = self.run_mutation_testing(project_data, processed_results)
            genetic_improvement = self.run_genetic_algorithm(project_data, processed_results)

            return {
                "results": processed_results,
                "model_results": processed_results,
                "mutation_testing": mutation_testing,
                "genetic_improvement": genetic_improvement
            }

        except Exception as e:
            self.logger.error(f"Error in parallel processing: {str(e)}")
            raise

    async def _process_single_model_async(self, model_name: str, prompts: Dict[str, str]) -> Dict[str, Any]:
        """Обработка одной модели в async режиме (Selectel Token Factory, OpenAI-совместимый API)"""
        try:
            message = await self._complete_async(
                "model_analysis", model_name, self._build_messages(prompts),
                self.max_tokens, self.temperature,
            )

            response_text = self._extract_message_text(message)

            return {
                "model": model_name,
                "response": response_text,
                "status": "success",
                "response_length": len(response_text)
            }

        except Exception as e:
            return {
                "model": model_name,
                "response": None,
                "status": "error",
                "error": str(e),
                "error_type": type(e).__name__
            }

    def process_with_models_sequential(self, project_data: str) -> Dict[str, Any]:
        """Обработка через несколько моделей последовательно (sync) with SDK compatibility"""
        results = []
        prompts = self._build_unified_prompt(project_data)

        for model_name in self.model_list:
            try:
                message = self._complete_sync(
                    "model_analysis", model_name, self._build_messages(prompts),
                    self.max_tokens, self.temperature,
                )

                response_text = self._extract_message_text(message)

                result = {
                    "model": model_name,
                    "response": response_text,
                    "status": "success",
                    "response_length": len(response_text)
                }
                results.append(result)

            except Exception as e:
                result = {
                    "model": model_name,
                    "response": None,
                    "status": "error",
                    "error": str(e),
                    "error_type": type(e).__name__
                }
                results.append(result)

        mutation_testing = self.run_mutation_testing(project_data, results)
        genetic_improvement = self.run_genetic_algorithm(project_data, results)

        return {
            "results": results,
            "model_results": results,
            "mutation_testing": mutation_testing,
            "genetic_improvement": genetic_improvement
        }

    def generate_code_review(
        self,
        project_data: str,
        results: List[Dict[str, Any]],
        mutation_testing: Dict[str, Any] = None,
        genetic_improvement: Dict[str, Any] = None
    ) -> Dict[str, Any]:
        """Генерация code review на основе результатов всех моделей"""
        mutation_testing = mutation_testing or self.run_mutation_testing(project_data, results)
        genetic_improvement = genetic_improvement or self.run_genetic_algorithm(project_data, results)
        review_prompt = (
            "You are an expert code reviewer. Analyze the project and the following model outputs "
            "to provide a comprehensive code review.\n\n"
            "PROJECT CODE:\n"
            f"{project_data[:3000]}\n\n"  # Ограничиваем для контекста
            "MODEL ANALYSIS RESULTS:\n"
        )

        for result in results:
            review_prompt += f"\n--- Model: {result['model']} ---\n"
            review_prompt += f"Status: {result['status']}\n"
            if result['status'] == 'success' and result['response']:
                review_prompt += f"Analysis: {result['response'][:500]}\n"
            elif result['status'] == 'error':
                review_prompt += f"Error: {result['error']}\n"

        if mutation_testing:
            review_prompt += "\nMUTATION TESTING SUMMARY:\n"
            review_prompt += mutation_testing.get("mutation_summary", "No mutation summary available")
            review_prompt += "\nMUTATION TESTING DETAILS:\n"
            review_prompt += mutation_testing.get("mutation_findings", "No mutation findings available")

        if genetic_improvement:
            review_prompt += "\nGENETIC IMPROVEMENT SUMMARY:\n"
            review_prompt += genetic_improvement.get("generation_summary", "No genetic improvement summary available")
            review_prompt += "\nGENETIC IMPROVEMENT RESULT:\n"
            review_prompt += genetic_improvement.get("best_solution", "No genetic improvement result available")

        try:
            # Используем первую модель для code review
            review_model = self.model_list[0] if self.model_list else DEFAULT_MODEL
            system_text = "You are a senior code reviewer. Provide detailed, actionable feedback."

            review_message = self._complete_sync(
                "code_review", review_model,
                [
                    {"role": "system", "content": system_text},
                    {"role": "user", "content": review_prompt},
                ],
                4096, 0.3,
            )

            return {
                "review": self._extract_message_text(review_message),
                "summary": self._generate_summary(results),
                "recommendations": self._generate_recommendations(results, genetic_improvement),
                "mutation_testing": mutation_testing,
                "genetic_improvement": genetic_improvement,
                "status": "success"
            }

        except Exception as e:
            return {
                "review": f"Error generating code review: {str(e)}",
                "summary": "Review generation failed",
                "recommendations": self._generate_recommendations(results, genetic_improvement),
                "mutation_testing": mutation_testing,
                "genetic_improvement": genetic_improvement,
                "status": "error",
                "error": str(e)
            }

    # ---------- Wake-sleep hot loop / decompiler (LLM side) ----------

    def _model_for(self, index: int) -> str:
        if not self.model_list:
            return DEFAULT_MODEL
        return self.model_list[min(index, len(self.model_list) - 1)]

    def generate_structured_knowledge(self, project_data: str) -> Dict[str, Any]:
        """Wake phase, generator LLM: project code -> strict JSON knowledge facts."""
        prompt = (
            "You are the generator of the WAKE phase of a knowledge system. "
            "Convert the project code into a strict knowledge graph. "
            "Return ONLY a JSON object with this exact shape:\n"
            '{"facts": [{"subject": "...", "predicate": "defines|imports|calls|references|handles|is_async", '
            '"object": "...", "confidence": 0.9}]}\n'
            "Entity labels: Module:<name>, Function:<path>:<name>, Class:<path>:<name>, "
            "Exception:<name>, Constant:<path>:<NAME>. "
            "Only include facts that are true for the provided code. No prose, no markdown fences.\n\n"
            f"PROJECT CODE:\n{project_data[:20000]}"
        )
        model = self._model_for(0)
        try:
            message = self._complete_sync(
                "wake_generator", model,
                [
                    {"role": "system", "content": "You are a precise compiler from source code to knowledge graphs. Output only valid JSON."},
                    {"role": "user", "content": prompt},
                ],
                2048, 0.1,
            )
            text = self._extract_message_text(message)
            return {
                "status": "success",
                "model": model,
                "facts": self._parse_facts_json(text),
                "raw": text[:2000],
            }
        except Exception as e:
            return {"status": "error", "model": model, "error": str(e), "facts": []}

    @staticmethod
    def _parse_facts_json(text: str) -> List[Dict[str, Any]]:
        try:
            cleaned = (text or "").strip()
            if cleaned.startswith("```"):
                cleaned = cleaned.strip("`").strip()
                if cleaned.lower().startswith("json"):
                    cleaned = cleaned[4:].strip()
            start, end = cleaned.index("{"), cleaned.rindex("}") + 1
            data = json.loads(cleaned[start:end])
        except Exception:
            return []
        raw_facts = data.get("facts") if isinstance(data, dict) else data
        if not isinstance(raw_facts, list):
            return []
        facts: List[Dict[str, Any]] = []
        for item in raw_facts[:200]:
            if not isinstance(item, dict):
                continue
            subject = str(item.get("subject") or "").strip()
            obj = str(item.get("object") or "").strip()
            predicate = str(item.get("predicate") or "references").strip()
            if not subject or not obj:
                continue
            try:
                confidence = float(item.get("confidence", 0.5))
            except (TypeError, ValueError):
                confidence = 0.5
            facts.append({
                "subject": subject,
                "predicate": predicate,
                "object": obj,
                "confidence": max(0.0, min(1.0, confidence)),
            })
        return facts

    def review_structured_knowledge(
        self, project_data: str, accepted_facts: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Wake phase, reviewer LLM: checks the generator's knowledge facts."""
        model = self._model_for(1 if len(self.model_list) > 1 else 0)
        facts_text = json.dumps(accepted_facts[:100], indent=2, ensure_ascii=False)
        prompt = (
            "You are the reviewer of the WAKE phase. A generator LLM produced the knowledge facts "
            "below from the project code. Verify each fact against the code, mark which are wrong or "
            "unsupported, and note the most important missing facts. Be concise.\n\n"
            f"GENERATED FACTS:\n{facts_text}\n\nPROJECT CODE:\n{project_data[:15000]}"
        )
        try:
            message = self._complete_sync(
                "wake_reviewer", model,
                [
                    {"role": "system", "content": "You are a strict reviewer of machine-generated knowledge facts."},
                    {"role": "user", "content": prompt},
                ],
                2048, 0.2,
            )
            return {"status": "success", "model": model, "review": self._extract_message_text(message)}
        except Exception as e:
            return {"status": "error", "model": model, "error": str(e), "review": None}

    def decompile_knowledge(
        self, wake_report: Dict[str, Any], sleep_report: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Decompiler LLM: translates surviving cold-loop findings into human language."""
        model = self._model_for(0)
        payload = {
            "new_knowledge": sleep_report.get("survivors", []),
            "contradictions": sleep_report.get("contradictions", []),
            "compression": sleep_report.get("compression", {}),
            "kb_stats_before": sleep_report.get("kb_stats_before"),
            "kb_stats_after": sleep_report.get("kb_stats_after"),
        }
        prompt = (
            "You are the DECOMPILER of a wake-sleep knowledge system. The SLEEP phase ran with all "
            "LLMs off and produced the verified findings below about a knowledge base. Translate them "
            "into a short precise human-readable report (max 300 words). Keep technical terms; do not "
            "invent facts.\n\n"
            + json.dumps(payload, indent=2, ensure_ascii=False)[:12000]
        )
        try:
            message = self._complete_sync(
                "decompiler", model,
                [
                    {"role": "system", "content": "You translate formal knowledge-graph findings into clear human language."},
                    {"role": "user", "content": prompt},
                ],
                1500, 0.2,
            )
            return {"status": "success", "model": model, "llm_used": True, "text": self._extract_message_text(message)}
        except Exception as e:
            return {"status": "error", "model": model, "error": str(e), "text": None}

    def run_mutation_testing(self, project_data: str, results: List[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Run local mutation testing with compilation (cold loop)."""
        return self.quality_engine.mutation_testing(
            project_data,
            test_command=getattr(self, "test_command", None),
            project_dir=getattr(self, "project_dir", None),
        )

    def run_genetic_algorithm(self, project_data: str, results: List[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Evolve local, actionable recommendations from project signals."""
        # Use local QualityEngine genetic improvements
        return self.quality_engine.genetic_improvement(project_data, results)

    def _generate_summary(self, results: List[Dict[str, Any]]) -> str:
        """Генерация сводки по результатам"""
        success_count = sum(1 for r in results if r['status'] == 'success')
        error_count = len(results) - success_count

        summary = f"Processed {len(results)} models: {success_count} successful, {error_count} errors\n\n"

        for result in results:
            status_icon = "[OK]" if result['status'] == 'success' else "[ERROR]"
            summary += f"{status_icon} {result['model']}: "
            if result['status'] == 'success':
                summary += f"OK ({result.get('response_length', 0)} chars)\n"
            else:
                summary += f"{result['error'][:60]}\n"

        return summary

    def _generate_recommendations(
        self, results: List[Dict[str, Any]], genetic_improvement: Dict[str, Any] = None
    ) -> str:
        """Генерация рекомендаций на основе результатов"""
        recommendations = []

        error_results = [r for r in results if r['status'] == 'error']
        if error_results:
            recommendations.append("[!] Check error results from models")

        success_results = [r for r in results if r['status'] == 'success']
        if len(success_results) > 1:
            recommendations.append("[i] Compare responses from different models")

        if genetic_improvement:
            for recommendation in genetic_improvement.get("recommendations", [])[:3]:
                recommendations.append(f"[GA] {recommendation}")

        if not recommendations:
            recommendations.append("[OK] All results are positive")

        return "\n".join(recommendations)