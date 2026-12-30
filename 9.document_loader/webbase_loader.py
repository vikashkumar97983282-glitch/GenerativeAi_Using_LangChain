from langchain_community.document_loaders import WebBaseLoader
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv


url ='https://vikash-portfolio-gh6s.onrender.com/about'

loader = WebBaseLoader(url)

docs = loader.load()



load_dotenv()

llm = HuggingFaceEndpoint(
    repo_id='deepseek-ai/DeepSeek-V4-Flash-0731',
    task='text-generation'
)

model = ChatHuggingFace(llm=llm)

prompt = PromptTemplate(
    template="Answer the following question \n {question} from the following text \n {text}",
    input_variables=["question","text"]
)

parser = StrOutputParser()

chain = prompt | model | parser


print(chain.invoke({"question":"what is your goal", "text": docs[0].page_content}))


# print(len(docs))
# print(docs[0].page_content)