import joblib

import pandas as pd
import numpy as np

from sklearn.base import BaseEstimator

from cdqa.retriever.tfidf_doc_ranker import train_document_retriever, predict_document_retriever
from cdqa.utils.converter import filter_paragraphs, generate_squad_examples
from cdqa.reader.bertqa_sklearn import BertProcessor, BertQA


class QAPipeline(BaseEstimator):
    """
    A scikit-learn implementation of the whole cdQA pipeline
    """

    def __init__(self,
                 model=None,
                 bert_version="bert-base-uncased",
                 do_lower_case=True,
                 is_training=False,
                 version_2_with_negative=False,
                 max_seq_length=384,
                 doc_stride=128,
                 max_query_length=64,
                 verbose=False,
                 custom_weights=False,
                 train_batch_size=32,
                 predict_batch_size=8,
                 learning_rate=5e-5,
                 num_train_epochs=3.0,
                 warmup_proportion=0.1,
                 n_best_size=20,
                 max_answer_length=30,
                 verbose_logging=False,
                 no_cuda=False,
                 seed=42,
                 gradient_accumulation_steps=1,
                 local_rank=-1,
                 fp16=False,
                 loss_scale=0,
                 null_score_diff_threshold=0.0,
                 output_dir='.',
                 server_ip='',
                 server_port=''):

        if model == None:
            self.model = BertQA(bert_version,
                                custom_weights,
                                train_batch_size,
                                predict_batch_size,
                                learning_rate,
                                num_train_epochs,
                                warmup_proportion,
                                n_best_size,
                                max_answer_length,
                                verbose_logging,
                                no_cuda,
                                seed,
                                gradient_accumulation_steps,
                                do_lower_case,
                                local_rank,
                                fp16,
                                loss_scale,
                                version_2_with_negative,
                                null_score_diff_threshold,
                                output_dir,
                                server_ip,
                                server_port)
        elif type(model) == str:
            self.model = joblib.load(model)
        else:
            self.model = model

        self.processor = BertProcessor(bert_version,
                                       do_lower_case,
                                       is_training,
                                       version_2_with_negative,
                                       max_seq_length,
                                       doc_stride,
                                       max_query_length,
                                       verbose)

    def fit(self, df):

        self.df = df
        self.article_vectorizer, self.tfidf_matrix = train_document_retriever(df['content'])

        return self

    def fit_bert(self, X, y=None):

        return self.model.fit(X, y)

    def predict(self, question, paragraphs=None, top_n=3, verbose=False):

        article_indices = predict_document_retriever(question=question,
                                                     paragraphs=paragraphs,
                                                     vectorizer=self.article_vectorizer,
                                                     tfidf_matrix=self.tfidf_matrix,
                                                     top_n=top_n,
                                                     metadata=self.df,
                                                     verbose=verbose)

        squad_examples = generate_squad_examples(question=question,
                                                 article_indices=article_indices,
                                                 metadata=self.df)

        examples, features = self.processor.fit_transform(squad_examples)

        return self.model.predict((examples, features))

    def answer(self, question, paragraphs=None, top_n=3, verbose=False):

        final_answer, _, _, _ = self.predict(question, paragraphs, top_n, verbose)

        return final_answer
