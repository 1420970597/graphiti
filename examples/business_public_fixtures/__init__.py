"""Public synthetic acceptance inputs for the business document pipeline.

The package holds only original, fictional civilian observatory/museum source
content. ``builder`` renders deterministic PDFs and manifest declarations with
PyMuPDF; no real corpus, customer data, model, graph, or network access is used.

Run ``python -m examples.business_public_fixtures`` from the repository root to
write the artifacts into the ignored ``output/business_public_fixtures`` folder.
"""

from examples.business_public_fixtures import content

__all__ = ['content']
