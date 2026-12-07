from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.messages import HumanMessage, SystemMessage
from typing import Dict, Any, List
import os
import logging
from dotenv import load_dotenv

load_dotenv()
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def format_tech_stack(value) -> str:
    """Tech stack may be a list (from JSON) or a comma-joined string (from ChromaDB metadata)."""
    if not value:
        return "N/A"
    if isinstance(value, str):
        return value
    return ", ".join(str(v) for v in value)


class EmailGenerator:
    def __init__(
        self,
        model_name: str = "llama-3.3-70b-versatile",
        temperature: float = 0.7,
    ):
        load_dotenv()
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError(
                "GROQ_API_KEY is not set. Add it to your .env file or enter it in the sidebar."
            )

        self.model_name = model_name
        self.temperature = temperature
        self.llm = ChatGroq(
            model=model_name,
            temperature=temperature,
            groq_api_key=api_key, # type: ignore
        )

        logger.info(
            f"Initialized EmailGenerator with model: {model_name}"
        )

    def generate_email(self, job_description: str,
                       portfolio_items: List[Dict[str, Any]]) -> str:
        portfolio_text = self._format_portfolio_items(portfolio_items)

        template = """
        You are an expert career coach and professional resume writer.
        Write a compelling cold email for a job application based on the following information:

        JOB DESCRIPTION:
        {job_description}

        RELEVANT PORTFOLIO PROJECTS:
        {portfolio_text}

        INSTRUCTIONS:
        1. Write a professional and personalized cold email to the hiring manager
        2. Highlight specific portfolio projects that match the job requirements
        3. Show enthusiasm for the role and company
        4. Include a clear call to action
        5. Keep it concise (200-300 words)
        6. Use a professional tone
        7. Mention specific technologies and skills from the portfolio
        8. Do not use placeholders like [Your Name] - write as if you are the candidate

        EMAIL:
        """

        prompt = PromptTemplate(
            template=template,
            input_variables=["job_description", "portfolio_text"]
        )

        try:
            formatted_prompt = prompt.format(
                job_description=job_description,
                portfolio_text=portfolio_text
            )

            messages = [
                SystemMessage(content="You are a professional email writer specializing in job applications."),
                HumanMessage(content=formatted_prompt)
            ]

            response = self.llm.invoke(messages)
            email_content = response.content
            if isinstance(email_content, list):
                email = ''.join(str(item) for item in email_content)
            else:
                email = str(email_content)

            logger.info("Email generated successfully")
            return email

        except Exception as e:
            logger.error(f"Error generating email: {e}")
            return f"Error generating email: {str(e)}"

    def _format_portfolio_items(self, items: List[Dict[str, Any]]) -> str:
        formatted = ""
        for idx, item in enumerate(items, 1):
            formatted += f"""
            Project {idx}: {item.get('project', 'Unknown')}
            Role: {item.get('role', 'Not specified')}
            Tech Stack: {format_tech_stack(item.get('tech_stack'))}
            Description: {item.get('description', 'No description')}
            Outcome: {item.get('outcome', 'Not specified')}
            ---
            """
        return formatted.strip()

    def generate_email_with_context(self, job_description: str,
                                   portfolio_results: Dict[str, Any]) -> str:
        portfolio_items = []
        if portfolio_results and 'metadatas' in portfolio_results:
            metadatas = portfolio_results['metadatas'][0]
            documents = portfolio_results['documents'][0]

            for i, metadata in enumerate(metadatas):
                item = metadata.copy()
                if i < len(documents):
                    item['description'] = documents[i]
                portfolio_items.append(item)

        return self.generate_email(job_description, portfolio_items)
