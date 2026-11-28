# AgentAI quality rules DSL.
#
# Declarative replacement of the hardcoded rules in QualityEngine:
# trigger rules (source -> recommendation candidates), LLM-output mining,
# candidate fitness for the genetic improvement, and MetricsTree
# hotspot thresholds. Edit this file to change behavior - no code changes.

# --- trigger rules -----------------------------------------------------
# A rule fires when its predicate matches the project source; the
# recommendation text is then added as a genetic-improvement candidate.

rule exception_paths
    when contains_all "try:" "except"
    then recommend "Add tests for exception paths and verify error messages remain actionable."

rule async_paths
    when regex "async def|asyncio"
    then recommend "Test async cancellation, timeout, and failure propagation explicitly."

rule conditionals
    when contains_any "if "
    then recommend "Cover both branches of each conditional with boundary-value tests."

# --- mining: extract candidates from LLM output lines -------------------

mine
    min_length 25
    strip_chars " -*"
    keep_if regex "test|fix|error|exception|bug|recommend"

# --- fitness: candidate score = normalized length + weighted bonuses ---

fitness
    base length_cap 140
    bonus 0.35 when regex "test|tests"
    bonus 0.25 when regex "error|exception|boundary|async"

# --- hotspot thresholds for MetricsTree --------------------------------
# "higher is worse" metrics use warn/crit, "lower is worse" (mi) use
# warn_below/crit_below.

thresholds
    cyclomatic warn 10 crit 20
    npath warn 16 crit 64
    cognitive warn 15 crit 30
    mi warn_below 60 crit_below 30
