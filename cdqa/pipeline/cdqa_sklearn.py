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

    def __init__(self, model, metadata, bert_version='bert-base-uncased', **kwargs):

        # Separating kwargs
        kwargs_bertqa = {key: value for key, value in kwargs.items()
                         if key in BertQA.__init__.__code__.co_varnames}

        kwargs_processor = {key: value for key, value in kwargs.items()
                            if key in BertProcessor.__init__.__code__.co_varnames}

        kwargs_retriever = {key: value for key, value in kwargs.items()
                            if key in TfidfRetriever.__init__.__code__.co_varnames}

        if not model:
            self.model = BertQA(self.bert_version, **kwargs_bertqa)
        elif type(model) == str:
            self.model = joblib.load(model)
        else:
            self.model = model

        self.metadata = metadata
        self.bert_version = bert_version

        self.processor_train = BertProcessor(self.bert_version,
                                             is_training=True,
                                             **kwargs_processor)

        self.processor_predict = BertProcessor(self.bert_version,
                                               is_training=False,
                                               **kwargs_processor)

        self.retriever = TfidfRetriever(self.metadata, **kwargs_retriever)

    def fit(self, X, y=None, fit_reader=False):
        """ Fit the QAPipeline object to a list of documents in a dataframe
        """
        if not fit_reader:
            self.retriever.fit(X)
        else:
            # TO DO

        return self

    def predict(self, X):
        """ Compute prediction of an answer to a question

        Parameters
        ----------
        TO DO

        Returns
        -------
        TO DO
        """

        closest_docs_indices = self.retriever.predict(X)
        squad_examples = generate_squad_examples(question=X,
                                                 closest_docs_indices=closest_docs_indices,
                                                 metadata=self.metadata)
        examples, features = self.processor_predict.fit_transform(X=squad_examples)
        prediction = self.model.predict((examples, features))

        return prediction
