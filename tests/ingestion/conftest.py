import pytest

from rag_pipeline.ingestion.models import ParsedDocument


def word_counter(text: str) -> int:
    """Simple token counter for tests: one word = one token. Avoids downloading tiktoken data."""
    return len(text.split())


SAMPLE_MARKDOWN = """# Employee Handbook

Welcome to the company. This handbook explains our main policies.

## Leave Policy

Employees get 24 days of paid leave per year.

Unused leave can be carried forward up to 10 days.

<!-- PageBreak -->

### Sick Leave

Sick leave needs a doctor's note after 3 days.

## Expense Policy

<table>
<tr><th>Item</th><th>Limit</th></tr>
<tr><td>Hotel</td><td>5000 per night</td></tr>
<tr><td>Meals</td><td>1500 per day</td></tr>
</table>

Claims must be filed within 30 days.
"""


@pytest.fixture
def sample_doc() -> ParsedDocument:
    return ParsedDocument(
        source_path="data/hr/handbook.pdf",
        title="Employee Handbook",
        collection="hr_policies",
        markdown=SAMPLE_MARKDOWN,
        page_count=2,
    )
