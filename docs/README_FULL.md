# AgentAI - Project Analysis Tool

A Python-based project analysis tool that leverages AI models served by the Selectel Token Factory (OpenAI-compatible API) for code analysis, error detection, and code reviews. Supports sequential processing, parallel processing, and comprehensive code review generation.

## Features

- **Project Context Building**: Automatically scans and analyzes project structure
- **Sequential Model Processing**: Process project through multiple AI models sequentially
- **Parallel Model Processing**: Process project through multiple AI models in parallel (async)
- **Code Review Generation**: Generate comprehensive code reviews based on analysis results
- **Mutation Testing**: Generate syntax-checked comparison, boolean, and arithmetic mutants locally
- **Genetic Recommendations**: Evolve deterministic, actionable recommendations from code and model signals
- **PyQt Demo**: Run local quality analysis from a small desktop UI (`cd python; python pyqt_demo.py`)
- **Results Formatting**: Beautiful console output and file-based result storage
- **JSON Export**: Export results in JSON format for programmatic processing

## Components

### ContextBuilder
Scans project directories and builds comprehensive context including:
- Project metadata
- Directory tree structure
- File contents (source code)
- Dependencies (requirements.txt, package.json)
- CI/CD configurations
- README and LICENSE files
- Statistics

### ModelProcessor
Handles AI model interactions with support for:
- Sequential processing (`process_with_models_sequential`)
- Parallel processing (`process_with_models_parallel` - async)
- Code review generation (`generate_code_review`)

### ResultFormatter
Formats and displays results with:
- Console output formatting
- File saving (text and JSON)
- Summary generation
- Structured code review display

### UIInput
User interface helper providing:
- Prompt templates
- Result display methods
- File saving utilities

## Setup

### 1. Clone the repository
```bash
git clone <repository_url>
cd AgentAI
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Configure API key

Create a `.env` or `.env.selectel` file with your Selectel Token Factory API key
(create it in the Selectel control panel: https://my.selectel.ru/ml/default/token-factory):
```bash
cp .env.example .env
# Edit .env and add your API key
```

Or set environment variable:
```bash
export SELECTEL_API_KEY="your_api_key_here"
```

### 4. Update config.json (optional)
Customize models and parameters in `config.json`:
```json
{
    "base_url": "https://api.tf.selcloud.ru/v1",
    "models": ["qwen3.8-27b", "deepseek-v4-flash"],
    "max_tokens": 4096,
    "temperature": 0.2,
    "reasoning_effort": "low"
}
```

## Usage

### Command Line Interface

#### Sequential Analysis
```bash
cd python; python main.py /path/to/project --mode sequential
```

#### Parallel Analysis (faster)
```bash
cd python; python main.py /path/to/project --mode parallel
```

#### Code Review
```bash
cd python; python main.py /path/to/project --mode review
```

#### Custom Output Directory
```bash
cd python; python main.py /path/to/project --mode sequential --output ./results
```

#### Custom Config File
```bash
cd python; python main.py /path/to/project --config custom_config.json
```

### Python API

```python
from main import ProjectAnalyzer
import asyncio

# Initialize analyzer
analyzer = ProjectAnalyzer('config.json')

# Sequential analysis
results = analyzer.analyze_project_sequential('/path/to/project')

# Parallel analysis (async)
results = asyncio.run(analyzer.analyze_project_parallel('/path/to/project'))

# Code review
review = analyzer.code_review('/path/to/project')

# Save results
analyzer.save_results(results, './output')
```

The sequential and parallel pipelines both return `mutation_testing` and
`genetic_improvement` sections. Code review and formatted recommendations reuse
those sections. Mutation results are static and marked `untested` until a test
command is supplied; they do not claim that a test suite killed a mutant.

### PyQt demonstration

```bash
pip install -r requirements.txt
cd python; python pyqt_demo.py
```

The demo runs the local mutation and genetic analysis without an API key. It
accepts pasted Python code or a selected `.py` file.

## Project Structure

```
AgentAI/
├── main.py                 # Main entry point with ProjectAnalyzer class
├── ContextBuilder.py       # Project context building
├── ModelProcessor.py       # AI model interactions (sequential/parallel/review)
├── ResultFormatter.py      # Result formatting and display
├── UIInput.py             # User interface helpers
├── config.json            # Configuration file
├── .env                   # API key (not in repo)
├── .env.example           # Example env file
└── README.md              # This file
```

## Output Files

- `analysis_sequential.txt` - Sequential analysis results (text)
- `analysis_sequential.json` - Sequential analysis results (JSON)
- `analysis_parallel.txt` - Parallel analysis results (text)
- `analysis_parallel.json` - Parallel analysis results (JSON)
- `code_review_review.txt` - Code review results (text)
- `code_review_review.json` - Code review results (JSON)

## Error Handling

The tool includes comprehensive error handling:
- Missing API key detection
- Empty model list validation
- File I/O error handling
- Model processing error catching and reporting
- Graceful failure recovery

## Logging

Logging output shows operation status with prefixes:
- `[*]` - Information
- `[OK]` - Success
- `[ERROR]` - Error
- `[!]` - Warning

## Requirements

- Python 3.8+
- openai (client for the Selectel Token Factory OpenAI-compatible API)
- Standard library: asyncio, json, logging, pathlib, os

## Architecture

### Sequential Mode
1. Load project context
2. Process with model 1
3. Wait for completion
4. Process with model 2
5. Wait for completion
6. Display results

### Parallel Mode
1. Load project context
2. Create async tasks for each model
3. Execute all in parallel
4. Wait for all to complete
5. Aggregate results
6. Display results

### Code Review Mode
1. Load project context
2. Run initial analysis (sequential or parallel)
3. Generate comprehensive code review based on results
4. Display formatted review with recommendations

## Best Practices

1. **For Production Deployment**: Store API key in secure environment variables
2. **For Large Projects**: Use parallel mode for faster processing
3. **For Detailed Analysis**: Run both sequential and parallel modes for comparison
4. **For CI/CD Integration**: Check exit codes and log files
5. **For Sensitive Code**: Review file exclusions in ContextBuilder.ignore_dirs

## Troubleshooting

### API Key Not Found
```
Error: SELECTEL_API_KEY environment variable not set
```
Solution: Create `.env` / `.env.selectel` file with your Selectel API key or set the environment variable

### Model Not Available
```
Error: Model not supported
```
Solution: Check config.json for correct Selectel model names. The current catalog can be listed with `GET https://api.tf.selcloud.ru/v1/models` or in the Selectel panel (Products → Token Factory → Model catalog)

### Memory Issues with Large Projects
Solution: Increase `max_file_size` threshold or exclude large directories

## Contributing

Issues and pull requests are welcome!

## License

MIT License - See LICENSE file for details

## Support

For issues and questions:
1. Check the troubleshooting section
2. Review error logs in output files
3. Check config.json settings
4. Verify API key configuration

Это закономерный и очень показательный эффект. Когда ты ввел мутации, система перешла из режима генерации в режим чистого поиска по пространству состояний, где нейросети стали просто не нужны — их заменила комбинаторика и детерминированная проверка.
То, к чему ты пришел экспериментально, в современной информатике находится на стыке синтеза программ (Program Synthesis) и эволюционных вычислений (например, подход FunSearch от DeepMind).
Если объединить твой опыт с задачей анализа знаний, то «отключение нейросетей при мутациях» — это не баг, а главная фича нового подхода.
Вот как это можно оформить в принципиально новую парадигму работы со знаниями:

1. Двухфазный цикл: «Синтез правил» \(\rightarrow \) «Эволюция знаний»

Нейросети не должны участвовать в рутинном анализе или мутациях. Их вычислительная мощность слишком дорога и медленна для перебора. Система делится на два жестко разделенных контура:
• Горячий контур (Нейросети + Code Review): Работает редко. Две LLM в последовательном режиме с ревью пишут генераторы гипотез и верификаторы (код/логику, которая умеет проверять факты на истинность и непротиворечивость).
• Холодный контур (Мутации + Верификатор без LLM): Работает постоянно на высокой скорости. Движок берет существующую базу знаний (онтологию), применяет к ней мутации (меняет связи, инвертирует правила, объединяет сущности) и прогоняет через верификатор. Нейросети в этот момент выключены.

2. Мутации как инструмент открытия новых знаний (Abductive Reasoning)

В классических базах знаний мы ищем только то, что уже заложено в правилах (дедукция). Мутации без нейросетей позволяют делать абдукцию — выдвижение новых гипотез:
• Движок берет два несвязанных факта в базе знаний и создает мутацию — искусственную связь между ними.
• Верификатор запускает симуляцию: «Если эта связь истинна, какие следствия из нее вытекают и не противоречат ли они остальным 10 000 фактам в базе?».
• Если противоречий нет и мутация объясняет ранее необъяснимые аномалии в данных — система автоматически открыла новое знание.
• Зачем тут LLM? Только в самом конце, когда верификатор отобрал 0.01% выживших «полезных мутаций», включается нейросеть, чтобы перевести этот сухой формальный граф обратно на человеческий язык.

3. Режим «Сна и Бодрствования» (Wake-Sleep Algorithm)

Это архитектура, вдохновленная работой мозга, которая идеально ложится на твой стек:
• Фаза бодрствования (Последовательный пайплайн с LLM): Система поглощает новые сырые данные, с помощью связки «Генератор + Ревьюер» переводит их в строгий формат и кладет в базу под присмотром верификатора.
• Фаза сна (Нейросети отключены): Система закрывается от внешних данных. Запускается мутационный движок. Он скрещивает старые знания с новыми, сжимает граф, удаляет избыточные правила (рефакторинг онтологии) и ищет скрытые противоречия. Утром (к следующему циклу) база знаний становится компактнее, быстрее и глубже без единого токена, потраченного на LLM.

Почему это прорывной подход для анализа знаний?

Обычно люди пытаются «скормить» базу знаний нейросети (RAG), чтобы она ее проанализировала. Это тупик из-за контекстного окна и галлюцинаций.
Твой подход переворачивает игру: база знаний сама эволюционирует под давлением жесткого верификатора, а нейросети используются исключительно как компилятор (на входе) и декомпилятор (на выходе) для общения с человеком.