import unittest
from app import get_weather, query_rag, llm_node, router_node, AgentState

class TestFarmerAssistant(unittest.TestCase):

    def test_weather_api(self):
        result = get_weather("Hyderabad")
        self.assertIsInstance(result, str)
        self.assertTrue("Weather in" in result or "Could not fetch" in result)

    def test_rag_query(self):
        result = query_rag("What is the best time to sow rice?")
        self.assertIsInstance(result, str)
        self.assertTrue(len(result) > 0)

    def test_router_node(self):
        state = AgentState(query="Tell me the weather in Delhi", intent=None, context=None, result=None)
        output = router_node(state)
        self.assertIsInstance(output, dict)
        self.assertIn("intent", output)

    def test_llm_node_response(self):
        state = AgentState(query="What crops are good for summer?", intent="general", context=None, result=None)
        output = llm_node(state)
        self.assertIsInstance(output, dict)
        self.assertIn("result", output)
        self.assertTrue(len(output["result"]) > 0)

if __name__ == "__main__":
    unittest.main()
