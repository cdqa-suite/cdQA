import joblib

import pandas as pd
import numpy as np

from sklearn.base import BaseEstimator

from cdqa.retriever.tfidf_sklearn import TfidfRetriever
from cdqa.utils.converter import filter_paragraphs, generate_squad_examples
from cdqa.reader.bertqa_sklearn import BertProcessor, BertQA


class QAPipeline(BaseEstimator):
    """
    A scikit-learn implementation of the whole cdQA pipeline

    Parameters
    ----------
    metadata : pandas.DataFrame
        dataframe containing your corpus of documents metadata
        header should be of format: date, title, category, link, abstract, paragraphs, content.
    model : str or .joblib object of a version of BERT model with sklearn wrapper, optional
    bert_version : str
        Bert pre-trained model selected in the list: bert-base-uncased,
        bert-large-uncased, bert-base-cased, bert-large-cased, bert-base-multilingual-uncased,
        bert-base-multilingual-cased, bert-base-chinese.
    do_lower_case : bool, optional
        Parameter for BertProcessor and BertQA. Whether to lower case the input text. True for uncased models, False for cased models.
    version_2_with_negative : bool, optional
        Parameter for BertProcessor and BertQA. If true, the SQuAD examples contain some that do not have an answer.
    max_seq_length : int, optional
        Parameter for BertProcessor. The maximum total input sequence length after WordPiece tokenization. Sequences
        longer than this will be truncated, and sequences shorter than this will be padded.
    doc_stride : int, optional
        Parameter for BertProcessor. Parameter for BertProcessor. When splitting up a long document into chunks, how much stride to take between chunks.
    max_query_length : int, optional
        Parameter for BertProcessor. The maximum number of tokens for the question. Questions longer than this will
        be truncated to this length.
    verbose : bool, optional
        Parameter for BertProcessor. If true, all of the warnings related to data processing will be printed.

    If parameter `model` is None:
        custom_weights : bool, optional
            Parameter for BertQA model. [description] (the default is False)
        train_batch_size : int, optional
            Parameter for BertQA model. Total batch size for training. (the default is 32)
        predict_batch_size : int, optional
            Parameter for BertQA model. Total batch size for predictions. (the default is 8)
        learning_rate : float, optional
            Parameter for BertQA model. The initial learning rate for Adam. (the default is 5e-5)
        num_train_epochs : float, optional
            Parameter for BertQA model. Total number of training epochs to perform. (the default is 3.0)
        warmup_proportion : float, optional
            Parameter for BertQA model. Proportion of training to perform linear learning rate warmup for. E.g., 0.1 = 10%%
            of training. (the default is 0.1)
        n_best_size : int, optional
            Parameter for BertQA model. The total number of n-best predictions to generate in the nbest_predictions.json
            output file. (the default is 20)
        max_answer_length : int, optional
            Parameter for BertQA model. The maximum length of an answer that can be generated. This is needed because the start
            and end predictions are not conditioned on one another. (the default is 30)
        verbose_logging : bool, optional
            Parameter for BertQA model. If true, all of the warnings related to data processing will be printed.
            A number of warnings are expected for a normal SQuAD evaluation. (the default is False)
        no_cuda : bool, optional
            Parameter for BertQA model. Whether not to use CUDA when available (the default is False)
        seed : int, optional
            Parameter for BertQA model. random seed for initialization (the default is 42)
        gradient_accumulation_steps : int, optional
            Parameter for BertQA model. Number of updates steps to accumulate before performing a backward/update pass. (the default is 1)
        local_rank : int, optional
            Parameter for BertQA model. local_rank for distributed training on gpus (the default is -1)
        fp16 : bool, optional
            Parameter for BertQA model. Whether to use 16-bit float precision instead of 32-bit (the default is False)
        loss_scale : int, optional
            Parameter for BertQA model. Loss scaling to improve fp16 numeric stability. Only used when fp16 set to True.
            0 (default value): dynamic loss scaling.
            Positive power of 2: static loss scaling value. (the default is 0)
        null_score_diff_threshold : float, optional
            Parameter for BertQA model. If null_score - best_non_null is greater than the threshold predict null. (the default is 0.0)
        output_dir : str, optional
            Parameter for BertQA model. The output directory where the model checkpoints and predictions will be written. (the default is '.')
        server_ip : str, optional
            Parameter for BertQA model. Can be used for distant debugging. (the default is '')
        server_port : str, optional
            Parameter for BertQA model. Can be used for distant debugging. (the default is '')

    Examples
    --------
    >>> from cdqa.pipeline.qa_pipeline import QAPipeline
    >>> qa_pipe = QAPipeline(model='bert_qa_squad_vCPU-sklearn.joblib')
    >>> qa_pipe.fit(df)
    >>> final_prediction, all_predictions, all_nbest_json, scores_diff_json = qa_pipe.predict(question='When BNP Paribas was created?')
    >>> answer = qa_pipe.answer(question='When BNP Paribas was created?')

    """

    def __init__(self,
                 metadata,
                 model=None,
                 bert_version="bert-base-uncased",
                 do_lower_case=True,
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

        # Separating kwargs
        kwargs_bertqa = {key: value for key, value in kwargs.items()
                         if key in BertQA.__init__.__code__.co_varnames}

        kwargs_processor = {key: value for key, value in kwargs.items()
                            if key in BertProcessor.__init__.__code__.co_varnames}

        kwargs_retriever = {key: value for key, value in kwargs.items()
                            if key in TfidfRetriever.__init__.__code__.co_varnames}

        if not model:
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

        self.processor = BertProcessor(bert_model=bert_version,
                                       do_lower_case=do_lower_case,
                                       is_training=False,
                                       version_2_with_negative=version_2_with_negative,
                                       max_seq_length=max_seq_length,
                                       doc_stride=doc_stride,
                                       max_query_length=max_query_length,
                                       verbose=verbose)

        self.retriever = TfidfRetriever(metadata)

    def fit(self, ):
        """ Fit the QAPipeline object to a list of documents in a dataframe
        """

        self.df = df
        self.article_vectorizer, self.tfidf_matrix = train_document_retriever(df['content'])

        return self

    def fit_bert(self, X, y=None):
        """ Train the BertQA model of QAPipeline object
        """

        return self.model.fit(X, y)

    def predict(self, question, paragraphs=None, top_n=3, verbose=False):
        """ Compute prediction of answers to a question

        Parameters
        ----------
        question: str
            The question to answer
        paragraphs: iterable
            an iterable which yields either str, unicode or file objects
        top_n : int
            maximum number of top articles to retrieve
        verbose : bool, optional
            If true, all of the warnings related to data processing will be printed.

        Returns
        -------
        best_prediction: str
            The best predicted answer
        all_predictions: OrderedDict
            Dictionnaire with all answers for the considered paragraphs
        all_nbest: OrderedDict
            [description]
        scores_diff: OrderedDict
            [description]
        """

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
        """ Returns the best answer to a question

        Parameters
        ----------
        question: str
            The question to answer
        paragraphs: iterable
            an iterable which yields either str, unicode or file objects
        top_n : int
            maximum number of top articles to retrieve
        verbose : bool, optional
            If true, all of the warnings related to data processing will be printed.

        Returns
        -------
        final_answer: str
            The best possible answer to a question
        """

        final_answer, _, _, _ = self.predict(question, paragraphs, top_n, verbose)

        return final_answer
