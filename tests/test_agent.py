import os
import unittest
from unittest.mock import patch

from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.messages import AIMessage
from langchain_openai import ChatOpenAI
from openai import OpenAIError

from ai_langgraph import agent, main


class AgentTests(unittest.TestCase):
    def setUp(self):
        env = patch.dict(
            os.environ,
            {
                "OPENAI_API_KEY": "offline",
                "LANGSMITH_TRACING": "false",
                "LANGCHAIN_TRACING_V2": "false",
            },
        )
        env.start()
        self.enterContext(patch("dotenv.load_dotenv"))
        self.enterContext(patch("ai_langgraph.load_dotenv"))
        self.addCleanup(env.stop)
        self.addCleanup(agent._retriever.cache_clear)

    def test_missing_key(self):
        os.environ["OPENAI_API_KEY"] = " "
        with self.assertRaisesRegex(ValueError, "OPENAI_API_KEY"):
            agent.build_graph()

    def test_tools(self):
        self.assertEqual(
            agent.get_employee_info.invoke({"name": "Said"}),
            {"name": "Said", "salary": 12000, "seniority": 5},
        )
        draft = agent.send_mail.invoke(
            {"email": "demo@example.com", "subject": "Test", "content": "Bonjour"}
        )
        for value in ("Simulation", "demo@example.com", "Test", "Bonjour"):
            self.assertIn(value, draft)

    @patch.object(agent, "OpenAIEmbeddings")
    def test_local_search(self, embeddings):
        embeddings.return_value = DeterministicFakeEmbedding(size=32)
        for passage in (agent.PROFILE[0], agent.PROFILE[5]):
            hits = agent.kb_search.invoke({"query": passage}).split("\n\n")
            self.assertEqual(len(hits), 5)
            self.assertEqual(hits[0], passage)
        embeddings.assert_called_once()

    @patch.object(agent, "OpenAIEmbeddings")
    @patch.object(ChatOpenAI, "bind_tools")
    def test_graph_tool_loop(self, bind, embeddings):
        from langchain_core.runnables import RunnableLambda

        answers = iter(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "call1",
                            "name": "get_employee_info",
                            "args": {"name": "Said"},
                        }
                    ],
                ),
                AIMessage(content="OK"),
            ]
        )
        bind.return_value = RunnableLambda(lambda messages: next(answers))
        import graph

        result = graph.graph.invoke({"messages": [("user", "Salaire de Said ?")]})
        self.assertIn("12000", result["messages"][-2].content)
        self.assertEqual(result["messages"][-1].text, "OK")
        embeddings.assert_not_called()

    @patch("ai_langgraph.build_graph")
    def test_console_error(self, build):
        build.return_value.invoke.side_effect = OpenAIError("secret")
        with self.assertRaises(SystemExit) as error:
            main()
        self.assertNotIn("secret", str(error.exception))

    @patch.object(agent, "Chroma")
    @patch.object(agent, "OpenAIEmbeddings")
    def test_retry_after_failure(self, embeddings, chroma):
        embeddings.side_effect = [OpenAIError("offline"), embeddings.return_value]
        with self.assertRaises(OpenAIError):
            agent.kb_search.invoke({"query": "nom"})
        chroma.from_texts.return_value.as_retriever.return_value.invoke.return_value = []
        self.assertEqual(agent.kb_search.invoke({"query": "nom"}), "")
        self.assertEqual(embeddings.call_count, 2)
