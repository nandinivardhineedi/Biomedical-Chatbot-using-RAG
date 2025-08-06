#Importing Libraries
from langchain_community.document_loaders import PyPDFDirectoryLoader #Load pdf & read text & extract the text
from langchain.text_splitter import RecursiveCharacterTextSplitter #For chunking
from langchain_community.embeddings import SentenceTransformerEmbeddings # For embeddings
from langchain.vectorstores import Chroma # Chroma for VectorBase
from langchain_community.llms import LlamaCpp # Llama for Loading LLM
from langchain.chains import RetrievalQA, LLMChain # For RetrievalQA

#For Chunking load the document
loader = PyPDFDirectoryLoader('/content/drive/MyDrive/BioMistral_Bot/')
docs = loader.load()
#chunking
text_splitter=RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50) #Dividing the pdf into chunks means token 1-300, 250-550.Their will be always 50 characters overlap
chunks=text_splitter.split_documents(docs) # It will create the chunks
#vector storage
vectorstore=Chroma.from_documents(chunks,embeddings)  #passing the  chunks and the embeddings into the VectorBase Chroma
#qerying
query="Who is at risk of heart disease?"
search_results=vectorstore.similarity_search(query) # search the results...Simliarity Search
#retrieval
retriever=vectorstore.as_retriever(search_kwargs={'k':5})  # Retriver and KNN Search K values will change based on the top needed values
retriever.get_relevant_documents(query)
#LLM Model Loading
LlamaCpp(
    Model_path="/content/drive/MyDrive/BioMistral_Bot",
    temperature=0.2,
    max_tokens=2048,
    top_p=1
)


Document:
Document(metadata={'producer': 'Microsoft® Word 2019', 'creator': 'Microsoft® Word 2019', 'creationdate': '2024-10-24T10:07:10+07:00', 'title': 'Bulletin of Electrical Engineering and Informatics', 'author': 'BEEI',
'keywords': 'artificial intelligence & soft computing; automation; big data & cloud computing; circuits & electronics; computer science & information technology; digital signal; electrical & power engineering; 
image & video processing; instrumentation & control engineering; internet of things; power electronics & drives; telecommunication system & technology;', 'moddate': '2024-10-24T10:07:10+07:00', 'source': '/content/drive/MyDrive/
BioMistral_Bot/The_Effect_of_Health_Promotion_on_the_Compliance_o.pdf', 'total_pages': 6, 'page': 2, 'page_label': '3'}, page_content='PROMOTOR : Jurnal Mahasiswa Kesehatan Masyarakat ISSN: 2654-8127  \n \n PROMOTOR : Jurnal Mahasiswa
Kesehatan Masyarakat, Vol. 8, No. 1, Februari 2025: 132-137 \n134 \nRESEARCH METHODS \nThis study uses a combination method (mixed method) with a sequential explanatory approach. This \nmethod involves two stages of data collection:
first, quantitative data collection and analysis, followed by \nqualitative data collection and analysis. The purpose of this approach is to strengthen the results of quantitative \nresearch with qualitative data obtained. This research
model can be seen in Figure 3.1, which shows the order \nof quantitative proof followed by qualitative. \nThis research was aimed at hypertension patients at the Teladan Health Center in Medan City, with \nquantitative and qualitative 
data collection carried out simultaneously. Quantitative data were collected through \nquestionnaires measuring medication adherenc e, while qualitative data were obtained through in -depth \ninterviews with relevant informants. 
Table 3.1 shows the number of research subjects, with a total of 102 \npeople, consisting of the control group and the experiment totaling 51 people each. \nThe location of the research was carried out at the Teladan Health Center, 
Medan City and lasted from \nApril to July 2023. The research process includes an initial survey, data collection, analysis, report preparation, \nand a final seminar. The study populat ion consisted of 106 elderly people suffering 
from hypertension, with \nthe sample determined using the Slovin formula, which resulted in 51 respondents. Data collection involves \nprimary, secondary, and tertiary data categorized based on respondent character istics and information 
from \nother sources. \nThe data collection method was carried out through interviews using questionnaires for primary data, \nas well as the collection of secondary and tertiary information from related documents and previous research 
\nreports. The data obtained will be analyzed by  validity and reliability tests. The validity of the measuring \ninstrument will be tested using the correlation formula, while the reliability will be tested by calculating \nCronbach\'s 
alpha value to ensure the consistency of the measuring instrument. \nQuantitative data analysis will be carried out using the SPSS application, which includes univariate and \nbivariate analysis. Univariate analysis aims to describe the 
characteristics of variables, while bivariate analysis \nwill test the relationship between variables. Qualitative data will be analyzed with data processing techniques \nthat include reduction, presentation, and conclusion drawn. The 
validity test of the data will be carried out \nthrough the source triangulation technique to ensure the credibility of the data collected. In addition, research \nethics is also a concern, with the protection of the identity of the 
respondents and the confidentiality of the \ninformation provided. \n \n \nRESEARCH RESULTS \nDescription of the Research Location \nThe Teladan Health Center is located on Jl. Sisingamangaraja No. 65, West Teladan Village, Medan 
\nKota District, which includes five villages with an area of about 229.1 Ha. The location of this health center is \nstrategic, bordering Maimun District to the n orth, Teladan Timur Village to the south, Medan Perjuangan to \nthe
east, and Simpang Limun to the west. The existence of this health center in the middle of an urban area \nallows relatively easy access for the community to get health services. \n \nVision and Mission of the Teladan Health Center 
\nThe Teladan Health Center has a vision to create a "Healthy and Prosperous Medan Community." The \nmission carried out includes efforts to encourage health -oriented development, increase community \nindependence in healthy living, 
and maintain and improve the quality of equitable and affordable health \nservices. With this vision and mission, the Teladan Health Center strives to make a significant contribution to \nimproving public health in the region. \n 
\nQuantitative Research Results \nThe results of the demographic analysis of the respondents showed that the majority of participants in \nthe experimental group were aged 51 -60 years (41.2%), while the control group also showed similar
\nproportions. In terms of occupation, most of the respon dents in the experimental group were traders (25.5%), \nwhile in the control group it was dominated by IRT (31.4%). The highest education achieved by the \nexperimental group was 
higher education (35.3%), while in the control group, upper secondary education \n(54.9%) was the highest. \n \nBivariate Data and Hypothesis Testing \nFrom the test using the Independent Samples T -Test, there were significant differences
in knowledge, \nattitudes, and actions of taking medication between the experimental and control groups after health promotion. \nThe experimental group showed an average increase in knowledge of 1.88 with a p < value of 0.000, while the')
