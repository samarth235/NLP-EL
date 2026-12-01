"""End-to-end Guardrail.verify() / repair() with the real exported models.
Skipped unless the fine-tuned model exists locally (pytest -m slow)."""
import pytest

import config

pytestmark = pytest.mark.slow
HAVE = (config.NLI_ONNX_INT8_DIR / "model_quantized.onnx").exists()


@pytest.fixture(scope="module")
def guard():
    if not HAVE:
        pytest.skip("no exported INT8 model under models/")
    from src.pipeline.pipeline import Guardrail

    return Guardrail(nli_path=str(config.NLI_ONNX_INT8_DIR), nli_backend="onnx", threads=2)


SOURCE = (config.ROOT / "examples" / "source_10k_excerpt.txt")


def test_verify_example(guard):
    src = SOURCE.read_text()
    rep = guard.verify("Net revenue was $4.2 trillion in fiscal 2023.", [src])
    assert rep.claims and rep.claims[0].evidence_refs
    assert all(c.status in {"supported", "contradicted", "unsupported", "uncertain", "no_evidence"} for c in rep.claims)


def test_repair_roundtrip_reverifies(guard):
    src = "Total revenue was $120.5 million in 2022 compared to $100.0 million in 2021."
    rep, fixed = guard.repair("Total revenue was $120.5 billion in 2022.", [src])
    assert rep.claims[0].final_verdict == "Contradicted"
    if fixed.changed:
        again = guard.verify(fixed.repaired, [src])
        assert all(c.final_verdict == "Entailed" for c in again.claims)
