from rag_helper import RAGBase
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import ConsoleSpanExporter, SimpleSpanProcessor
from sql_lite_span_exporter import SQLiteSpanExporter

provider = TracerProvider()
provider.add_span_processor(
    SimpleSpanProcessor(SQLiteSpanExporter("traces.db"))
)
trace.set_tracer_provider(provider)

tracer = trace.get_tracer("llm-zoomcamp")

class RAGTraced(RAGBase):

    def llm(self, prompt):
        with tracer.start_as_current_span("llm") as span:    
            input_messages = [
                {"role": "developer", "content": self.instructions},
                {"role": "user", "content": prompt}
            ]
            response = self.llm_client.responses.create(
                model=self.model,
                input=input_messages
            )
            span.set_attribute("input_tokens", response.usage.input_tokens)
            span.set_attribute("output_tokens", response.usage.output_tokens)
            return response

    def search(self, query, num_results=5):
        with tracer.start_as_current_span("search") as span: 
            return self.index.search(query, num_results=num_results)
            span.set_attribute("my_key", "my_value")

    def rag(self, query):
        with tracer.start_as_current_span("rag") as span:
            search_results = self.search(query)
            prompt = self.build_prompt(query, search_results)
            response = self.llm(prompt)
            return response.output_text
            span.set_attribute("my_key", "my_value")