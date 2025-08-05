from langsmith import Client, RunEvaluator
from langsmith.evaluation import RunEvaluator
from openevals.prompts import CONCISENESS_PROMPT
from openevals.llm import create_llm_as_judge
from langsmith.schemas import Run
from dotenv import load_dotenv

load_dotenv()

client = Client()

# create the evaluators
dummy_evaluator = create_llm_as_judge(prompt=CONCISENESS_PROMPT, model="openai:gpt-4o-mini", feedback_key="correctness", continuous=True)
sql_evaluator = create_llm_as_judge(prompt=CONCISENESS_PROMPT, model="openai:gpt-4o-mini", feedback_key="sql_correctness", continuous=True)
fallback_evaluator = create_llm_as_judge(prompt=CONCISENESS_PROMPT, model="openai:gpt-4o-mini", feedback_key="fallback_correctness", continuous=True)

def composite_evaluator(run: Run, example=None):
    """Conditional evaluator that runs different evaluations based on run tags"""
    
    # Check tags directly from run.tags (not metadata)
    run_tags = run.tags or []
    
    # Safely check example metadata - it might be None
    example_metadata = getattr(example, 'metadata', {}) or {}
    example_has_tag = example_metadata.get('your_metadata_tag', False)
    
    print(f"Run ID: {run.id}")
    print(f"Run tags: {run_tags}")
    print(f"Example metadata: {example_metadata}")
    print(f"Example has 'your_metadata_tag': {example_has_tag}")
    print("---")
    
    # Check for your actual tag name
    if example_has_tag or "your_metadata_tag" in run_tags:
        print("Running evaluator for 'your_metadata_tag'")
        return dummy_evaluator(
            inputs=run.inputs,
            outputs=run.outputs,
            reference_outputs=example.outputs if example else None
        )
    
    # If you want to add other conditional tags later:
    if "sql_query" in run_tags:
        print("Running SQL evaluator")
        return sql_evaluator(
            inputs=run.inputs,
            outputs=run.outputs,
            reference_outputs=example.outputs if example else None
        )
    
    # Fallback: run general evaluation for runs without specific tags
    print("No specific tags found, running fallback evaluator")
    return fallback_evaluator(
        inputs=run.inputs,
        outputs=run.outputs,
        reference_outputs=example.outputs if example else None
    )


# replace this wtih your actual target function that runs over your application.
def target_function(query: str) -> str:
    return f"the answer is {query}"


experiment = client.evaluate(
    target_function,
    data="legal-case-brief-datasets",  # Replace with your dataset name
    evaluators=[composite_evaluator],
    experiment_prefix="conditional_eval_experiment"
)
