"""
SQL Database Query Tool using LangChain
"""
import os
from typing import Dict, Any, Optional
from pydantic import BaseModel, Field
from langchain_community.utilities import SQLDatabase
from langchain_community.tools.sql_database.tool import QuerySQLDatabaseTool
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
import pandas as pd


class QueryOutputModel(BaseModel):
    """Model for SQL query output"""
    query: str = Field(description="The SQL query to execute")


class DatabaseQueryTool:
    """
    Database query tool that converts natural language to SQL and executes queries
    """
    def __init__(self, db_uri: str, llm: ChatOllama):
        self.db = SQLDatabase.from_uri(db_uri)
        self.llm = llm
        self.query_tool = QuerySQLDatabaseTool(db=self.db)
    
    def get_schema(self) -> str:
        """Get database schema information"""
        return self.db.get_table_info()
    
    def generate_sql(self, question: str) -> str:
        """
        Generate SQL query from natural language question
        """
        system_message = """You are an expert SQL query generator.
Generate ONLY valid SQL queries based on the user's question.

Database schema:
{table_info}

Rules:
- Return ONLY the SQL query, no explanations
- Use proper table and column names from the schema
- For French questions about "quantité" (quantity), "produite" (produced), look for columns like quantity, produced_quantity, qty, amount
- For "ligne" (line), look for line, line_name, line_id columns
- Use GROUP BY when aggregating data
- Use appropriate JOINs when needed

Return a valid SQL query.
"""
        
        prompt = ChatPromptTemplate.from_messages([
            ("system", system_message),
            ("human", "{input}")
        ])
        
        prompt_data = prompt.invoke({
            "input": question,
            "table_info": self.get_schema()
        })
        
        # Get structured SQL output
        structured_llm = self.llm.with_structured_output(QueryOutputModel)
        result = structured_llm.invoke(prompt_data)
        
        return result.query
    
    def execute_query(self, sql_query: str) -> Dict[str, Any]:
        """
        Execute SQL query and return results
        """
        try:
            result = self.query_tool.invoke(sql_query)
            
            # Parse result into structured format
            return {
                "success": True,
                "sql_query": sql_query,
                "result": result,
                "raw_result": result
            }
        except Exception as e:
            return {
                "success": False,
                "error": f"Query execution error: {str(e)}",
                "sql_query": sql_query
            }
    
    def query_from_natural_language(self, question: str) -> Dict[str, Any]:
        """
        Complete pipeline: natural language -> SQL -> execute -> results
        """
        try:
            # Generate SQL
            sql_query = self.generate_sql(question)
            
            # Execute query
            result = self.execute_query(sql_query)
            
            return result
            
        except Exception as e:
            return {
                "success": False,
                "error": f"Error processing query: {str(e)}"
            }


def query_database(question: str, db_config: Dict, llm: ChatOllama) -> str:
    """
    Main function to be used as a tool
    Query database using natural language
    """
    try:
        # Create database URI
        db_uri = f"mysql+mysqlconnector://{db_config['user']}:{db_config['password']}@{db_config['host']}:{db_config.get('port', 3306)}/{db_config['database']}"
        
        # Create tool instance
        db_tool = DatabaseQueryTool(db_uri, llm)
        
        # Execute query
        result = db_tool.query_from_natural_language(question)
        
        if result.get("success"):
            return f"SQL Query: {result['sql_query']}\n\nResults:\n{result['result']}"
        else:
            return f"Error: {result.get('error', 'Unknown error')}"
            
    except Exception as e:
        return f"Database query error: {str(e)}"