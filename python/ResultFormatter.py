import json
from typing import List, Dict, Any
from pathlib import Path


class ResultFormatter:
    def __init__(self):
        self.separator = "=" * 70

    def format_results(self, results: List[Dict[str, Any]]) -> str:
        """Форматирование результатов в строку"""
        output = []
        output.append(f"\n{self.separator}")
        output.append("ANALYSIS RESULTS")
        output.append(self.separator)

        for i, result in enumerate(results, 1):
            output.append(f"\n[{i}] Model: {result.get('model', 'Unknown')}")
            output.append(f"    Status: {result.get('status', 'Unknown')}")
            
            if result.get('status') == 'success' and result.get('response'):
                response = result['response']
                # Ограничиваем длину вывода
                if len(response) > 500:
                    output.append(f"    Response: {response[:500]}...")
                else:
                    output.append(f"    Response: {response}")
                output.append(f"    Length: {result.get('response_length', 0)} chars")
            elif result.get('status') == 'error':
                output.append(f"    Error: {result.get('error', 'Unknown error')}")
                output.append(f"    Error Type: {result.get('error_type', 'Unknown')}")

            output.append("")

        output.append(self.separator)
        return "\n".join(output)

    def display_results(self, results: List[Dict[str, Any]]) -> None:
        """Вывод результатов в консоль"""
        output = []
        output.append(f"\n{self.separator}")
        output.append("ANALYSIS RESULTS")
        output.append(self.separator)

        for i, result in enumerate(results, 1):
            output.append(f"\n[{i}] Model: {result.get('model', 'Unknown')}")
            output.append(f"    Status: {result.get('status', 'Unknown')}")
            
            if result.get('status') == 'success' and result.get('response'):
                response = result['response']
                if len(response) > 500:
                    output.append(f"    Response: {response[:500]}...")
                else:
                    output.append(f"    Response: {response}")
                output.append(f"    Length: {result.get('response_length', 0)} chars")
            elif result.get('status') == 'error':
                output.append(f"    Error: {result.get('error', 'Unknown error')}")
                output.append(f"    Error Type: {result.get('error_type', 'Unknown')}")

            output.append("")

        output.append(self.separator)
        
        # Print with safe encoding
        for line in output:
            try:
                print(line)
            except UnicodeEncodeError:
                # Skip lines with encoding issues
                safe_line = line.encode('ascii', 'ignore').decode('ascii')
                print(safe_line)

    def format_code_review(self, review_data: Dict[str, Any]) -> str:
        """Форматирование code review"""
        output = []
        output.append(f"\n{self.separator}")
        output.append("CODE REVIEW")
        output.append(self.separator)

        if review_data.get('status') == 'error':
            output.append(f"[ERROR] {review_data.get('error', 'Unknown error')}")
        else:
            output.append("\n=== REVIEW ===")
            output.append(review_data.get('review', 'No review available'))

            output.append("\n=== SUMMARY ===")
            output.append(review_data.get('summary', 'No summary available'))

            output.append("\n=== RECOMMENDATIONS ===")
            output.append(review_data.get('recommendations', 'No recommendations available'))

            mutation = review_data.get('mutation_testing') or {}
            output.append("\n=== MUTATION TESTING ===")
            output.append(mutation.get('mutation_summary', 'No mutation testing data available'))
            output.append(mutation.get('mutation_findings', ''))

            genetic = review_data.get('genetic_improvement') or {}
            output.append("\n=== GENETIC IMPROVEMENT ===")
            output.append(genetic.get('generation_summary', 'No genetic improvement data available'))
            output.append(genetic.get('best_solution', ''))

        output.append("")
        output.append(self.separator)
        return "\n".join(output)

    def display_code_review(self, review_data: Dict[str, Any]) -> None:
        """Вывод code review в консоль"""
        formatted = self.format_code_review(review_data)
        
        # Print with safe encoding
        for line in formatted.split('\n'):
            try:
                print(line)
            except UnicodeEncodeError:
                safe_line = line.encode('ascii', 'ignore').decode('ascii')
                print(safe_line)

    def format_wake_sleep(self, report: Dict[str, Any]) -> str:
        """Форматирование отчёта wake-sleep цикла"""
        wake = report.get('wake', {}) or {}
        sleep = report.get('sleep', {}) or {}
        decompiled = report.get('decompiled', {}) or {}

        output = []
        output.append(f"\n{self.separator}")
        output.append("WAKE-SLEEP CYCLE (two-loop knowledge analysis)")
        output.append(self.separator)

        output.append("\n=== WAKE PHASE (hot loop, LLMs ON) ===")
        output.append(f"LLM used: {wake.get('llm_used')}")
        if wake.get('generator_model'):
            output.append(f"Generator: {wake.get('generator_model')} | Reviewer: {wake.get('reviewer_model')}")
        output.append(
            f"LLM facts generated/accepted/rejected: "
            f"{len(wake.get('generated_facts', []))}/{len(wake.get('accepted_facts', []))}/{len(wake.get('rejected_facts', []))}"
        )
        stats = wake.get('kb_stats', {}) or {}
        output.append(
            f"Knowledge base after wake: {stats.get('facts', 0)} facts, "
            f"{stats.get('entities', 0)} entities, "
            f"{stats.get('anomalies', 0)} anomalies"
        )
        review = wake.get('review') or {}
        if review.get('review'):
            output.append("\n--- Reviewer notes (LLM) ---")
            output.append(str(review.get('review'))[:800])
        if wake.get('error'):
            output.append(f"[!] {wake.get('error')}")

        output.append("\n=== SLEEP PHASE (cold loop, LLMs OFF) ===")
        output.append(f"LLM used: {sleep.get('llm_used')}")
        for gen in sleep.get('generations', []) or []:
            applied = gen.get('applied')
            output.append(
                f"Generation {gen.get('generation')}: {gen.get('candidates')} candidates, "
                f"{gen.get('survivors')} survivors, best score {gen.get('best_score')}, "
                f"applied: {applied if applied else 'none'}"
            )

        survivors = sleep.get('survivors', []) or []
        output.append(f"\n--- New knowledge candidates ({len(survivors)}) ---")
        if not survivors:
            output.append("None: no mutation survived verification this cycle.")
        for i, s in enumerate(survivors[:5], 1):
            output.append(f"{i}. [{s.get('op')}] {s.get('description')} (score {s.get('score')})")
            for anomaly in (s.get('resolved') or [])[:2]:
                output.append(f"   explains anomaly: {anomaly}")

        contradictions = sleep.get('contradictions', []) or []
        output.append(f"\n--- Hidden contradictions ({len(contradictions)}) ---")
        if not contradictions:
            output.append("None found.")
        for c in contradictions[:5]:
            output.append(f"- {c.get('description')}")

        compression = sleep.get('compression', {}) or {}
        output.append("\n--- Ontology refactoring ---")
        output.append(
            f"Redundant facts removed: {compression.get('removed', 0)} "
            f"({compression.get('facts_before', 0)} -> {compression.get('facts_after', 0)})"
        )

        code_mutations = sleep.get('code_mutations') or {}
        if code_mutations:
            output.append("\n--- Code mutation testing (compiled) ---")
            output.append(code_mutations.get('mutation_summary', ''))
            output.append(code_mutations.get('mutation_findings', ''))

        output.append("\n=== DECOMPILATION (human language) ===")
        output.append(decompiled.get('text', 'No decompilation available'))
        output.append("")
        output.append(self.separator)
        return "\n".join(output)

    def display_wake_sleep(self, report: Dict[str, Any]) -> None:
        """Вывод отчёта wake-sleep в консоль"""
        formatted = self.format_wake_sleep(report)
        for line in formatted.split('\n'):
            try:
                print(line)
            except UnicodeEncodeError:
                print(line.encode('ascii', 'ignore').decode('ascii'))

    def save_to_file(self, content: str, filename: str) -> None:
        """Сохранение результатов в файл"""
        try:
            file_path = Path(filename)
            file_path.parent.mkdir(parents=True, exist_ok=True)
            with open(file_path, 'w', encoding='utf-8') as f:
                f.write(content)
            print(f"[OK] Results saved to: {file_path}")
        except Exception as e:
            print(f"[ERROR] Failed to save results: {e}")

    def save_json(self, data: Any, filename: str) -> None:
        """Сохранение результатов в JSON"""
        try:
            file_path = Path(filename)
            file_path.parent.mkdir(parents=True, exist_ok=True)
            with open(file_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            print(f"[OK] JSON saved to: {file_path}")
        except Exception as e:
            print(f"[ERROR] Failed to save JSON: {e}")

    def format_summary(self, results: List[Dict[str, Any]]) -> str:
        """Форматирование сводки по результатам"""
        success_count = sum(1 for r in results if r.get('status') == 'success')
        error_count = len(results) - success_count
        
        summary = []
        summary.append(f"\n{self.separator}")
        summary.append("SUMMARY")
        summary.append(self.separator)
        summary.append(f"\nTotal models processed: {len(results)}")
        summary.append(f"Successful: {success_count}")
        summary.append(f"Failed: {error_count}")
        summary.append("")
        
        for result in results:
            status_icon = "[OK]" if result.get('status') == 'success' else "[ERROR]"
            summary.append(f"{status_icon} {result.get('model', 'Unknown')}")
        
        summary.append(self.separator)
        return "\n".join(summary)
