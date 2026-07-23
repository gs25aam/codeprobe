from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.runner import _get_rag_dataset_spec


def test_rag_dataset_spec_handles_hf_aliases() -> None:
    assert _get_rag_dataset_spec("code_search_net", "python") == (
        "code-search-net/code_search_net",
        "python",
    )
    assert _get_rag_dataset_spec("code-search-net/code_search_net", "python") == (
        "code-search-net/code_search_net",
        "python",
    )
