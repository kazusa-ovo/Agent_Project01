from langchain_chroma import Chroma
from langchain_core.documents import Document
from utils.config_handler import chroma_config
from model.factory import embed_model
from langchain_text_splitters import RecursiveCharacterTextSplitter
from utils.path_tool import get_abs_path
from utils.file_handler import pdf_loader, txt_loader, listdir_with_allowed_type, get_file_md5_hex
from utils.logger_handler import logger
import os

class VectorStoreService:
    def __init__(self):
        self.vector_store = Chroma(
            collection_name = chroma_config["collection_name"],
            embedding_function = embed_model,
            persist_directory = chroma_config["persist_directory"]
        )

        self.spliter = RecursiveCharacterTextSplitter(
            chunk_size=chroma_config["chunk_size"],
            chunk_overlap=chroma_config["chunk_overlap"],
            separators=chroma_config["separators"],
            length_function=len,

        )

    def get_retriever(self):
        return self.vector_store.as_retriever(
            search_kwargs = {"k": chroma_config["k"]},

        )

    #  从数据文件夹内读取数据文件，转为向量存入数据库，同时计算md5值，做去重
    def load_document(self):

        def check_md5_hex(md5_for_check: str):
            if not os.path.exists(get_abs_path(chroma_config["md5_hex_store"])):
                #  如果文件不存在，创建一个空文件
                open(get_abs_path(chroma_config["md5_hex_store"]), "w",encoding="utf-8").close()
                return  False       # md5没处理过，返回False

            with open(get_abs_path(chroma_config["md5_hex_store"]), "r",encoding="utf-8") as f:
                for line in f.readlines():
                    line = line.strip()
                    if line == md5_for_check:
                        return True       # md5已处理过，返回True

                    return False      # md5未处理过，返回False

        def save_md5_hex(md5_for_check: str):
            with open(get_abs_path(chroma_config["md5_hex_store"]), "a",encoding="utf-8") as f:
                f.write(md5_for_check + "\n")

        def get_file_documents(read_path: str):
            if read_path.endswith(".pdf"):
                return pdf_loader(read_path)

            if read_path.endswith(".txt"):
                return txt_loader(read_path)

            return []

        allowed_files_path: list[str] = listdir_with_allowed_type(
            get_abs_path(chroma_config["data_path"]),
            tuple(chroma_config["allow_knowledge_file_type"])
        )

        for path in allowed_files_path:
            md5_hex = get_file_md5_hex(path)
            if check_md5_hex(md5_hex):
                logger.info(f"[加载知识库] 文件{path}已处理过，跳过")
                continue

            try:
                documents: list[Document] = get_file_documents(path)
                if not documents:
                    logger.warning(f"[加载知识库] 文件{path}内没有有效文本内容，跳过")
                    continue

                split_document = self.spliter.split_documents(documents)

                if not split_document:
                    logger.warning(f"[加载知识库] 文件{path}分片后没有有效内容，跳过")
                    continue

                # 将内容存入向量库中
                self.vector_store.add_documents(split_document)

                # 记录已经处理完毕的md5值，避免重复处理相同文件
                save_md5_hex(md5_hex)
                logger.info(f"[加载知识库] 文件{path}内容加载成功")
            except Exception as e:
                 # exc_info=True 会打印完整的异常信息，包括栈跟踪
                logger.error(f"[加载知识库] 文件{path}内容加载失败，错误信息：{str(e)}", exc_info=True)
                continue


if __name__ == '__main__':
    vs = VectorStoreService()
    vs.load_document()
    retriever = vs.get_retriever()
    results = retriever.invoke("迷路")
    for result in results:
        print("-----------------")
        print(result.page_content)


















































































