import os
import json
import asyncio
import logging
import sys
from pathlib import Path
from typing import Dict, Any

from ContextBuilder import ContextBuilder
from MetricsTree import MetricsTree
from ModelProcessor import ModelProcessor, iter_dotenv_candidates
from ResultFormatter import ResultFormatter
from TokenMeter import TokenMeter
from UIInput import UIInput
from WakeSleepEngine import WakeSleepEngine
from dsl import QualityDsl


logging.basicConfig(
    level=logging.INFO,
    format='[%(levelname)s] %(message)s'
)
logger = logging.getLogger(__name__)


class ProjectAnalyzer:
    def __init__(self, config_path: str = "config.json"):
        self.config = self._load_config(config_path)
        self.context_builder = ContextBuilder()
        self._model_processor = None
        self.formatter = ResultFormatter()
        self.ui = UIInput()

    @property
    def model_processor(self):
        """Lazily built so key-free modes (e.g. metrics) need no API key."""
        if self._model_processor is None:
            self._model_processor = ModelProcessor(self.config)
        return self._model_processor

    @model_processor.setter
    def model_processor(self, value):
        self._model_processor = value

    def _load_config(self, config_path: str) -> Dict[str, Any]:
        """Load configuration from config.json.

        Tries the provided path first, then searches parent directories (cwd and
        script location). If no config file is found, falls back to sensible
        defaults and continues. The SELECTEL_API_KEY environment variable is
        loaded if present; otherwise a warning is logged and api_key is left
        unset (None).
        """
        cfg_path = Path(config_path)

        # If the provided path doesn't exist, search upward from cwd and script dir
        if not cfg_path.exists():
            searched = False
            for base in (Path.cwd(), Path(__file__).resolve().parent):
                for parent in (base, *base.parents):
                    candidate = parent / config_path
                    if candidate.exists():
                        cfg_path = candidate
                        searched = True
                        break
                if searched:
                    break

        if cfg_path.exists():
            try:
                with open(cfg_path, 'r') as f:
                    config = json.load(f)
            except Exception as e:
                logger.error(f"Failed to parse config file '{cfg_path}': {e}")
                raise
        else:
            logger.warning(f"Config file '{config_path}' not found. Using defaults.")
            # Defaults mirror the repository's example config (Selectel Token Factory)
            config = {
                "base_url": "https://api.tf.selcloud.ru/v1",
                "models": ["qwen3.8-27b", "deepseek-v4-flash"],
                "max_tokens": 4096,
                "temperature": 0.2,
                "reasoning_effort": "low"
            }

        # Load API key from environment variable if present
        api_key = os.getenv('SELECTEL_API_KEY') or os.getenv('ANTHROPIC_API_KEY')
        if api_key:
            config['api_key'] = api_key
        else:
            logger.warning("SELECTEL_API_KEY environment variable not set. API calls will fail unless provided.")
            config.setdefault('api_key', None)

        return config

    def _prepare_processor(self, project_dir: str, test_command: str = None) -> None:
        """Point the model processor at the project (for mutation execution)."""
        self.model_processor.project_dir = project_dir
        self.model_processor.test_command = test_command

    def _finish(self, results: Dict[str, Any]) -> Dict[str, Any]:
        """Attach the per-scenario token report and print it (no LLM needed)."""
        if self._model_processor is not None:
            results["token_usage"] = self._model_processor.token_report()
            print(self._model_processor.token_meter.to_text())
        else:
            results["token_usage"] = {"scenarios": {}, "calls": [], "total_tokens": 0}
        return results

    def analyze_project_sequential(self, project_dir: str, test_command: str = None) -> Dict[str, Any]:
        """Analyze project using sequential model processing"""
        logger.info(f"[*] Analyzing project sequentially: {project_dir}")

        # Build project context
        logger.info("[*] Building project context...")
        project_context = self.context_builder.build_prompt_context(project_dir)
        self._prepare_processor(project_dir, test_command)

        # Process with models sequentially
        logger.info("[*] Processing with models sequentially...")
        with self.model_processor.token_meter.scenario("sequential"):
            results = self.model_processor.process_with_models_sequential(project_context)

        # Display results (support both dict and list return types)
        display_items = results.get('results', results) if isinstance(results, dict) else results
        self.formatter.display_results(display_items)

        return self._finish({
            "mode": "sequential",
            "results": results.get('results', results) if isinstance(results, dict) else results,
            "project_dir": project_dir
        })

    async def analyze_project_parallel(self, project_dir: str, test_command: str = None) -> Dict[str, Any]:
        """Analyze project using parallel model processing"""
        logger.info(f"[*] Analyzing project in parallel: {project_dir}")

        # Build project context
        logger.info("[*] Building project context...")
        project_context = self.context_builder.build_prompt_context(project_dir)
        self._prepare_processor(project_dir, test_command)

        # Process with models in parallel
        logger.info("[*] Processing with models in parallel...")
        with self.model_processor.token_meter.scenario("parallel"):
            results = await self.model_processor.process_with_models_parallel(project_context)

        # Display results (support both dict and list return types)
        display_items = results.get('results', results) if isinstance(results, dict) else results
        self.formatter.display_results(display_items)

        return self._finish({
            "mode": "parallel",
            "results": results.get('results', results) if isinstance(results, dict) else results,
            "project_dir": project_dir
        })

    def code_review(self, project_dir: str, analysis_results: list = None,
                    test_command: str = None) -> Dict[str, Any]:
        """Generate code review for the project"""
        logger.info(f"[*] Generating code review: {project_dir}")

        # Build project context
        logger.info("[*] Building project context...")
        project_context = self.context_builder.build_prompt_context(project_dir)
        if not analysis_results:
            self._prepare_processor(project_dir, test_command)

        quality_data = analysis_results if isinstance(analysis_results, dict) else {}
        model_results = quality_data.get("model_results", quality_data.get("results", analysis_results))

        # Generate code review
        logger.info("[*] Generating code review...")
        with self.model_processor.token_meter.scenario("code_review"):
            if not analysis_results:
                analysis_results = self.model_processor.process_with_models_sequential(project_context)
                quality_data = analysis_results if isinstance(analysis_results, dict) else {}
                model_results = quality_data.get("model_results",
                                                 quality_data.get("results", analysis_results))
            review = self.model_processor.generate_code_review(
                project_context,
                model_results,
                quality_data.get("mutation_testing"),
                quality_data.get("genetic_improvement"),
            )

        # Display review
        self.formatter.display_code_review(review)

        return self._finish({
            "mode": "code_review",
            "review": review,
            "project_dir": project_dir
        })

    def run_wake_sleep(self, project_dir: str, test_command: str = None,
                       generations: int = 3) -> Dict[str, Any]:
        """Run the two-loop wake-sleep cycle (LLM hot loop + LLM-off cold loop)."""
        logger.info(f"[*] Running WAKE-SLEEP cycle: {project_dir}")
        self._prepare_processor(project_dir, test_command)

        engine = WakeSleepEngine(self.context_builder, self.model_processor,
                                  sleep_generations=generations)

        with self.model_processor.token_meter.scenario("wake_sleep"):
            logger.info("[*] WAKE phase (hot loop: LLMs on)...")
            wake = engine.wake(project_dir)

            logger.info("[*] Building project context for the cold loop...")
            project_context = self.context_builder.build_prompt_context(project_dir)

            logger.info("[*] SLEEP phase (cold loop: LLMs off)...")
            sleep = engine.sleep(project_context, project_dir=project_dir,
                                  test_command=test_command)

            logger.info("[*] Decompiling results into human language...")
            decompiled = engine.decompile(wake, sleep)

        report = {
            "mode": "wake_sleep",
            "project_dir": project_dir,
            "wake": wake,
            "sleep": sleep,
            "decompiled": decompiled,
            "status": "success",
        }
        self.formatter.display_wake_sleep(report)
        return self._finish(report)

    def run_metrics(self, project_dir: str) -> Dict[str, Any]:
        """Compute the code-metrics tree (MetricsTree) with DSL thresholds."""
        logger.info(f"[*] Computing code metrics tree: {project_dir}")
        dsl = QualityDsl.load()
        tree = MetricsTree.build(project_dir, thresholds=dsl.thresholds or None)
        report = tree.to_dict()
        report["mode"] = "metrics"
        report["project_dir"] = project_dir
        report["hotspots"] = tree.hotspots()
        report["render"] = tree.render_text(sort_by="cyclomatic")
        print(tree.render_text(sort_by="cyclomatic"))

        hotspots = report["hotspots"]
        if hotspots:
            print(f"\n[!] Metric hotspots: {len(hotspots)}")
            for hotspot in hotspots[:10]:
                print(f"    [{hotspot['severity']}] {hotspot['metric']}="
                      f"{hotspot['value']} at {hotspot['qualified']} "
                      f"(threshold {hotspot['threshold']})")
        else:
            print("\n[OK] No metric hotspots above the DSL thresholds.")

        return self._finish(report)

    def save_results(self, results: Dict[str, Any], output_dir: str = ".") -> None:
        """Save analysis results to files"""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        mode = results.get('mode', 'unknown')
        from datetime import datetime
        timestamp = datetime.utcnow().strftime('%Y%m%dT%H%M%SZ')

        # Use project name if available for filenames
        project_name = Path(results.get('project_dir', '.')).name or 'project'

        # Save text results
        if mode == "code_review":
            text_file = output_path / f"{project_name}_code_review_{timestamp}.txt"
            json_file = output_path / f"{project_name}_code_review_{timestamp}.json"
            content = self.formatter.format_code_review(results.get('review', {}))
            self.formatter.save_to_file(content, str(text_file))
            self.formatter.save_json(results, str(json_file))
        elif mode == "wake_sleep":
            text_file = output_path / f"{project_name}_wake_sleep_{timestamp}.txt"
            json_file = output_path / f"{project_name}_wake_sleep_{timestamp}.json"
            content = self.formatter.format_wake_sleep(results)
            self.formatter.save_to_file(content, str(text_file))
            self.formatter.save_json(results, str(json_file))
        elif mode == "metrics":
            text_file = output_path / f"{project_name}_metrics_{timestamp}.txt"
            json_file = output_path / f"{project_name}_metrics_{timestamp}.json"
            content = results.get('render', '')
            self.formatter.save_to_file(content, str(text_file))
            self.formatter.save_json(results, str(json_file))
        else:
            text_file = output_path / f"{project_name}_analysis_{mode}_{timestamp}.txt"
            json_file = output_path / f"{project_name}_analysis_{mode}_{timestamp}.json"
            content = self.formatter.format_results(results.get('results', []))
            self.formatter.save_to_file(content, str(text_file))
            self.formatter.save_json(results, str(json_file))


def main():
    """Main entry point"""
    import argparse

    # Keep the CLI alive on non-UTF-8 consoles (e.g. cp1251) when printing
    # tree glyphs; unprintable characters are replaced instead of crashing.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass

    def load_dotenv_if_present():
        """Load simple .env / .env.selectel files (cwd/script dir and parents) into os.environ."""
        for dotenv in iter_dotenv_candidates():
            if not dotenv.exists():
                continue
            try:
                with open(dotenv, 'r', encoding='utf-8') as f:
                    for line in f:
                        line = line.strip()
                        if not line or line.startswith('#'):
                            continue
                        if '=' not in line:
                            continue
                        k, v = line.split('=', 1)
                        k = k.strip()
                        v = v.strip().strip('"').strip("'")
                        if k:
                            os.environ.setdefault(k, v)
                            logger.info(f"Loaded env var from {dotenv}: {k}=***")
            except Exception as e:
                logger.warning(f"Failed to read {dotenv}: {e}")

    # Minimal mock to run pipeline without external API calls
    class MockModelProcessor:
        def __init__(self, *args, **kwargs):
            self.model_list = ["mock-model"]
            self.token_meter = TokenMeter()

        def _mock_usage(self, step: str, prompt: int, completion: int) -> None:
            self.token_meter.record(step, "mock-model",
                                    {"prompt_tokens": prompt,
                                     "completion_tokens": completion}, 0.05)

        def token_report(self):
            return self.token_meter.report()

        def process_with_models_sequential(self, project_data: str):
            result = {
                "model": "mock-model",
                "response": "Mock analysis: project structure appears valid.",
                "status": "success",
                "response_length": 46
            }
            self._mock_usage("model_analysis", 512, 256)
            return {
                "results": [result],
                "model_results": [result],
                "mutation_testing": {"mutation_summary": "mock", "mutation_findings": "none"},
                "genetic_improvement": {"generation_summary": "mock", "best_solution": "none"}
            }

        async def process_with_models_parallel(self, project_data: str):
            return self.process_with_models_sequential(project_data)

        def generate_code_review(self, project_data: str, results, *args, **kwargs):
            self._mock_usage("code_review", 1024, 512)
            return {
                "review": "Mock code review: no obvious issues found.",
                "summary": "Mock summary",
                "recommendations": "No action required",
                "mutation_testing": {},
                "genetic_improvement": {},
                "status": "success"
            }

        def generate_structured_knowledge(self, project_data: str):
            return {"status": "success", "model": "mock-model", "facts": [], "raw": "mock"}

        def review_structured_knowledge(self, project_data: str, accepted_facts):
            return {"status": "success", "model": "mock-model",
                    "review": "Mock reviewer: generated facts accepted."}

        def decompile_knowledge(self, wake_report, sleep_report):
            return {"status": "success", "model": "mock-model", "llm_used": True,
                    "text": "Mock decompilation: sleep-cycle findings are stable."}

    parser = argparse.ArgumentParser(description='Project Analyzer using Selectel Token Factory AI Models')
    parser.add_argument('project_dir', nargs='?', default='.', help='Path to project directory to analyze (default: current directory)')
    parser.add_argument('--mode', choices=['sequential', 'parallel', 'review', 'wake-sleep', 'metrics'], default='sequential',
                        help='Analysis mode')
    parser.add_argument('--output', default='.', help='Output directory for results')
    parser.add_argument('--config', default='config.json', help='Path to config file')
    parser.add_argument('--dry-run', action='store_true', help='Run without external API calls (mock)')
    parser.add_argument('--test-command', default=None,
                       help='Test command executed against mutants (e.g. "python -m unittest discover -s tests")')
    parser.add_argument('--generations', type=int, default=3,
                       help='Number of sleep generations in wake-sleep mode (default: 3)')

    args = parser.parse_args()

    # Load .env files early so environment variables are available to ModelProcessor
    load_dotenv_if_present()

    try:
        # Initialize analyzer
        analyzer = ProjectAnalyzer(args.config)

        # Replace real model processor with mock when requested
        if args.dry_run:
            logger.info("[*] Dry run enabled - using MockModelProcessor (no external API calls)")
            analyzer.model_processor = MockModelProcessor()

        # Run analysis based on mode
        if args.mode == 'sequential':
            logger.info("[*] Running in SEQUENTIAL mode")
            results = analyzer.analyze_project_sequential(args.project_dir, args.test_command)
        elif args.mode == 'parallel':
            logger.info("[*] Running in PARALLEL mode")
            results = asyncio.run(analyzer.analyze_project_parallel(args.project_dir, args.test_command))
        elif args.mode == 'review':
            logger.info("[*] Running in CODE REVIEW mode")
            results = analyzer.code_review(args.project_dir, test_command=args.test_command)
        elif args.mode == 'wake-sleep':
            logger.info("[*] Running in WAKE-SLEEP mode")
            results = analyzer.run_wake_sleep(args.project_dir,
                                               test_command=args.test_command,
                                               generations=args.generations)
        elif args.mode == 'metrics':
            logger.info("[*] Running in METRICS mode")
            results = analyzer.run_metrics(args.project_dir)

        # Save results
        analyzer.save_results(results, args.output)
        logger.info("[OK] Analysis complete!")

    except Exception as e:
        logger.error(f"[ERROR] Analysis failed: {e}")
        raise


if __name__ == "__main__":
    main()
