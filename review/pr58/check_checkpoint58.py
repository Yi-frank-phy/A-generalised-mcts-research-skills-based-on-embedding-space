"""A checkpoint consumer must be able to annotate its own copy without affecting R."""
import sys
from pathlib import Path
root=Path.cwd()
sys.path[:0]=[str(root/'src'),str(root)]
from tests.helpers import completed_node
from dte_backend.runner import run_frontier_search
from dte_backend.models import BudgetSpec,DTERunSpec

def run(annotate):
    spec=DTERunSpec(problem='test problem', goal='test goal', embedding_dimension=128,
                    budget=BudgetSpec(max_iterations=2))
    nodes=[completed_node(node_id=k,claim='route '+k) for k in 'ab']
    seen=[]
    def observe(result):
        if result.execution_transitions and not seen:
            first=result.execution_transitions[0].child_transition
            seen.append(first.epistemic_change)
            if annotate:
                try:
                    first.epistemic_change='Local note for an exported checkpoint.'
                except (AttributeError,ValueError):
                    pass
    output=run_frontier_search(spec,initial_nodes=nodes,selection_quantiles=[.25,.25],
                               checkpoint_callback=observe)
    assert len(output.traces)==2 and len(seen)==1
    return (seen[0],output.execution_transitions[0].child_transition.epistemic_change,
            list(output.traces[1].realized_returns.values()))

def test_checkpoint_history():
    a,b=run(False),run(True)
    print(a,b)
    assert a[0]==a[1]==b[0]==b[1]
    assert a[2]==b[2] and len(a[2])==1

if __name__=='__main__':
    test_checkpoint_history()
