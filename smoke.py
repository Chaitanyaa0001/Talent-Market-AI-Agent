import logging
from langchain_core.messages import HumanMessage
from scout.llm import structured_call
from scout.schemas import BatchExtraction

logging.basicConfig(level=logging.WARNING)
msg = "Extract facts. [p1] Data Analyst | Acme | Needs SQL, Python and Power BI."
print(structured_call(BatchExtraction, [HumanMessage(content=msg)]))
