"""
Multi-Tool Chatbot with Web Search, SQL Database Query, and Chart Generation
"""
import os
import time
import json
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI
from langchain.agents import create_tool_calling_agent, AgentExecutor
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.memory import ConversationBufferWindowMemory
from langchain.callbacks.streaming_stdout import StreamingStdOutCallbackHandler
from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any

# Import custom tools - with error handling
try:
    from tool_web_search import web_search_tool
    from tool_sql_query import sql_query_tool
    TOOLS_AVAILABLE = True
except ImportError:
    TOOLS_AVAILABLE = False
    web_search_tool = None
    sql_query_tool = None

load_dotenv()


class ChartData(BaseModel):
    """Model for chart configuration"""
    type: str = Field(description="Chart type: 'line', 'bar', 'pie', 'area', 'donut'")
    categories: List[str] = Field(description="List of category labels for x-axis or pie slices")
    series: List[Dict[str, Any]] | List[float] = Field(description="For bar/line/area: list with dict containing 'name' and 'data'. For pie/donut: list of numbers")
    title: str = Field(description="Brief descriptive title for the chart")


class ResponseDecision(BaseModel):
    """Model for deciding response type"""
    needs_chart: bool
    chart_type: Optional[str] = None
    explanation: str


class MultiToolChatbot:
    """
    Chatbot with web search, SQL database query, and chart generation capabilities.
    """
    
    def __init__(self):
        try:
            # self.llm = ChatGoogleGenerativeAI(
            #     model="gemini-2.5-flash",
            #     temperature=0.7,
            #     streaming=True,
            #     callbacks=[StreamingStdOutCallbackHandler()]
            # )
            
            # self.decision_llm = ChatGoogleGenerativeAI(
            #     model="gemini-2.5-flash",
            #     temperature=0
            # )

            self.llm = ChatOpenAI(
                model="gpt-4.1",
                temperature=0.7,
                streaming=True,
                callbacks=[StreamingStdOutCallbackHandler()]
            )
            
            self.decision_llm = ChatOpenAI(
                model="gpt-4.1",
                temperature=0
            )
            
            if TOOLS_AVAILABLE:
                self.tools = [web_search_tool, sql_query_tool]
            else:
                self.tools = []
            
            self.memory = ConversationBufferWindowMemory(
                k=3,
                memory_key="chat_history",
                return_messages=True
            )
            
            self.prompt = ChatPromptTemplate.from_messages([
                ("system", self._get_system_message()),
                MessagesPlaceholder(variable_name="chat_history"),
                ("human", "{input}"),
                MessagesPlaceholder(variable_name="agent_scratchpad")
            ])
            
            if self.tools:
                agent = create_tool_calling_agent(self.llm, self.tools, self.prompt)
                self.agent_executor = AgentExecutor(
                    agent=agent,
                    tools=self.tools,
                    memory=self.memory,
                    verbose=True,
                    handle_parsing_errors=True
                )
            else:
                self.agent_executor = None
            
        except Exception as e:
            raise
    
    def _get_system_message(self) -> str:
        """Return the system message for the agent."""
        return """You are an intelligent assistant with access to two powerful tools:

1. **web_search**: Use this to search the internet for current information, news, facts, or any external knowledge.
2. **sql_database_query**: Use this to query the SQL database for stored data, statistics, or internal information.

IMPORTANT: When presenting numerical data, comparisons, or statistics:
- Always provide clear labels and values in your text response
- Format data in a structured way (e.g., "Product A: 1500, Product B: 1200")
- Don't refuse to show data - just present it clearly in text format
- The system will automatically create visualizations when appropriate

Guidelines:
- Use web_search for questions about current events, general knowledge, or anything not in the database
- Use sql_database_query for questions about data stored in the database
- Provide clear, conversational answers based on the tool results
- When showing numerical data, list it clearly with labels and values
- You can use both tools if needed to provide a comprehensive answer

Always be helpful, accurate, and conversational in your responses."""
    
    def _should_generate_chart(self, question: str, response: str) -> ResponseDecision:
        prompt = f"""Analyze this question and response to determine if a chart would be helpful.

Question: {question}
Response: {response[:800]}

A chart is helpful when the response contains:
- Multiple numerical values with labels/categories
- Comparisons between items
- Trends over time
- Distributions or percentages
- Rankings or top items

Chart types:
- bar: Best for comparing categories (sales by region, top products, etc.)
- line: Best for trends over time (monthly sales, daily metrics)
- pie/donut: Best for proportions and percentages (market share, distribution)
- area: Best for cumulative data over time

Respond with:
- needs_chart: true if response contains structured numerical data with 2+ data points
- chart_type: 'bar', 'line', 'pie', 'donut', 'area', or null
- explanation: Brief reason
"""

        try:
            structured_llm = self.decision_llm.with_structured_output(ResponseDecision)
            decision = structured_llm.invoke(prompt)
            return decision
        except:
            return ResponseDecision(needs_chart=False, chart_type=None, explanation="Error in decision")
    
    def _generate_chart_data(self, question: str, response: str, chart_type: str) -> Optional[dict]:
        prompt = f"""Extract numerical data from this response to create a {chart_type} chart.

Question: {question}
Response: {response}

Your task:
1. Find all numerical values with their labels/categories
2. Extract them precisely as they appear
3. Return ONLY valid JSON (no markdown, no explanation)

For bar/line/area charts:
{{
    "type": "{chart_type}",
    "categories": ["Label 1", "Label 2", "Label 3"],
    "series": [{{"name": "Data", "data": [value1, value2, value3]}}],
    "title": "Brief chart title"
}}

For pie/donut charts:
{{
    "type": "{chart_type}",
    "categories": ["Label 1", "Label 2", "Label 3"],
    "series": [value1, value2, value3],
    "title": "Brief chart title"
}}

IMPORTANT:
- Return ONLY the JSON object, no other text
- Extract ONLY actual numbers from the response
- Keep labels short and clear
- Ensure categories and data have the same length
- If you can't find clear numerical data, return {{"type": "none"}}"""

        try:
            result = self.decision_llm.invoke(prompt)
            raw_response = result.content.strip()
            
            if raw_response.startswith("```json"):
                raw_response = raw_response[7:]
            if raw_response.startswith("```"):
                raw_response = raw_response[3:]
            if raw_response.endswith("```"):
                raw_response = raw_response[:-3]
            
            raw_response = raw_response.strip()
            chart_data = json.loads(raw_response)
            
            if chart_data.get("type") == "none" or not chart_data.get("series"):
                return None
                
            if chart_type in ['bar', 'line', 'area']:
                if isinstance(chart_data.get("series"), list) and len(chart_data["series"]) > 0:
                    if isinstance(chart_data["series"][0], dict) and "data" in chart_data["series"][0]:
                        if len(chart_data["series"][0]["data"]) >= 2:
                            return chart_data
            elif chart_type in ['pie', 'donut']:
                if isinstance(chart_data.get("series"), list) and len(chart_data["series"]) >= 2:
                    return chart_data
            
            return None
            
        except json.JSONDecodeError:
            return None
        except Exception:
            return None
    
    def chat(self, user_input: str) -> tuple[str, float, Optional[dict]]:
        start_time = time.time()
        chart_config = None
        answer = None
        
        try:
            if self.agent_executor:
                response = self.agent_executor.invoke({"input": user_input})
                answer = response.get("output")
                
                if not answer or not str(answer).strip():
                    answer = "I couldn't find information to answer your question. Please try a different query."
            else:
                response = self.llm.invoke(user_input)
                answer = response.content if response else None
                
                if not answer or not str(answer).strip():
                    answer = "Sorry, I couldn't generate a response. Please try again."
            
            if answer and str(answer).strip():
                decision = self._should_generate_chart(user_input, str(answer))
                
                if decision.needs_chart and decision.chart_type:
                    chart_data = self._generate_chart_data(user_input, str(answer), decision.chart_type)
                    
                    if chart_data and chart_data.get("series"):
                        chart_config = {
                            "type": chart_data.get("type"),
                            "categories": chart_data.get("categories"),
                            "series": chart_data.get("series"),
                            "title": chart_data.get("title")
                        }
            
        except Exception as e:
            error_msg = str(e)
            if "PERMISSION_DENIED" in error_msg or "429" in error_msg:
                answer = "The service is currently busy or rate-limited. Please try again in a moment."
            elif "Authentication" in error_msg or "API" in error_msg:
                answer = "There's an issue with the service connection. Please try again."
            elif "timeout" in error_msg.lower():
                answer = "The request took too long. Please try a simpler question."
            else:
                answer = f"An error occurred: {error_msg[:100]}"
        
        if not answer:
            answer = "Sorry, I couldn't process your request. Please try again."
        
        latency = time.time() - start_time
        return answer, latency, chart_config
    
    def reset_memory(self):
        self.memory.clear()