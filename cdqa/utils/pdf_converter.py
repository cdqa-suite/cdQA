import os
import re
from tika import parser
import pandas as pd


def ask_pdf_repo():
    repo = input("Entrez le chemin du répertoire : ")
    list_pdf = os.listdir(repo)
    return repo, list_pdf


def pdf_converter():
    repo, list_pdf = ask_pdf_repo()
    data = pd.DataFrame(columns=['date', 'title', 'category', 'link',
                                 'abstract', 'paragraphs', 'content'])
    for i, pdf in enumerate(list_pdf):
        data.loc[i] = [None, pdf, pdf, repo+pdf, pdf, None, None]

    for i, pdf in enumerate(list_pdf):
        link = repo+pdf
        data.loc[i] = [None, pdf, pdf, link, pdf, None, None]
        raw = parser.from_file(repo+pdf)
        s = raw['content']
        paragraphs = re.split(u'\n(?=\u2028|[A-Z-0-9])', s)

        list_par = []
        for p in paragraphs:
            if len(p) >= 200:
                list_par.append(p.replace('\n', ''))
            data.loc[i, 'paragraphs'] = list_par
            data.loc[i, 'content'] = '\n'.join(list_par)
    return data

def main():
    data = pdf_converter()
    #print(data.head())


if __name__ == '__main__':
    main()


