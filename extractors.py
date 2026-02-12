from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser

class FinancialAnalystSystem:
    def __init__(self, model_name="llama3.2:1b"):
        # We use format="json" to force the CPU to strictly follow JSON rules
        self.json_llm = ChatOllama(model=model_name, temperature=0, format="json")

    def get_super_agent(self):
        """One Agent, One Prompt, Three Insights."""
        prompt = ChatPromptTemplate.from_template(
            "Analyze this financial report. Perform three tasks:\n"
            "1. Extract: company_name, revenue_mil, net_income_mil, margin, outlook.\n"
            "2. Summarize: A 2-sentence executive summary.\n"
            "3. Compare: Categorize as 'Leader', 'Average', or 'At Risk' with reason.\n"
            "Return ONLY a JSON object with keys: 'metrics', 'summary', 'analysis'.\n"
            "\nText: {text}"
        )
        return prompt | self.json_llm | JsonOutputParser()