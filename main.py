# SPDX-License-Identifier: GPL-3.0-or-later
#
# Copyright (C) 2026 Lucachinou
#
# This file is part of the project "RAG Template".
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
# See the GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program. If not, see <https://www.gnu.org/licenses/>.


from langchain.chains.retrieval_qa.base import RetrievalQA
from langchain_community.llms.ollama import Ollama
from langchain_community.retrievers import BM25Retriever
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.documents import Document
from langchain_community.vectorstores import chroma
from langchain_community.llms import Ollama

documents = [
    Document(page_content="This is an example document. You can put any docs here!"),
]

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

db = chroma.Chroma.from_documents(documents, embeddings)

retriever = db.as_retriever()
llm = Ollama(model="llama3.1:8b")

rag_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriever,
    return_source_documents=True,
)

result = rag_chain.invoke("Explique ce qu'est RAG en IA")
print(result)

result = retriever.invoke("Deep learning")
for document in result:
    print(document.page_content)