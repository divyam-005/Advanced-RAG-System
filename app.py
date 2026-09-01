import gradio as gr

from src.generation import ask_question


def chat(question):

    if not question.strip():
        return "Please enter a question."

    result = ask_question(question)

    answer = result.get(
        "answer",
        "No answer generated."
    )

    citations = result.get(
        "citations",
        []
    )

    if citations:

        answer += "\n\nSources:\n"

        for citation in citations:

            article = citation.get(
                "article"
            )

            page = citation.get(
                "page"
            )

            chunk_id = citation.get(
                "chunk_id"
            )

            if article:

                answer += (
                    f"- {article}, "
                    f"Page {page} "
                    f"({chunk_id})\n"
                )

            else:

                answer += (
                    f"- Page {page} "
                    f"({chunk_id})\n"
                )

    return answer


demo = gr.Interface(

    fn=chat,

    inputs=gr.Textbox(
        label="Ask a question",
        placeholder="Who elects the President of India?"
    ),

    outputs=gr.Textbox(
        label="Answer"
    ),

    title="Advanced RAG System",

    description=(
        "Ask questions about the Constitution of India. "
        "Answers are generated using retrieval, reranking, "
        "and citation validation."
    )
)


if __name__ == "__main__":

    demo.launch()