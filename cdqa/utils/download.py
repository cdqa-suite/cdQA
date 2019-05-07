import os
import wget
import requests
from github import Github


def download_squad_assets():
    squad_urls = [
        'https://rajpurkar.github.io/SQuAD-explorer/dataset/train-v1.1.json',
        'https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json',
    ]
    dir = 'data'
    if not os.path.exists(dir):
        os.makedirs(dir)

    print('Downloading: SQUAD datasets')

    for squad_url in squad_urls:
        squad_file = squad_url.split('/')[-1]
        if not os.path.exists(os.path.join(dir, squad_file)):
            wget.download(url=squad_url, out='data')


def download_releases_assets():
    token = os.environ['token']
    g = Github(token)

    repo = g.get_repo('fmikaelian/cdQA')

    headers = {
        'Authorization': 'token {}'.format(token),
        'Accept': 'application/octet-stream'
    }

    # download models
    models = ['bert_qa_squad_v1.1_sklearn', 'bert_qa_squad_vCPU']

    for model in models:
        print('\nDownloading: {}'.format(model))
        release = repo.get_release(model)
        assets = release.get_assets()

        for asset in assets:
            print(asset.name, asset.url)
            if (os.path.splitext(asset.name)[1] == '.bin') or (os.path.splitext(asset.name)[1] == '.joblib') or (asset.name == 'bert_config.json'):
                directory = 'models'
            else:
                directory = 'logs'
            if not os.path.exists(os.path.join(directory, release.tag_name)):
                os.makedirs(os.path.join(directory, release.tag_name))
            if not os.path.exists(os.path.join(directory, release.tag_name, asset.name)):
                response = requests.get(asset.url, headers=headers)
                with open(os.path.join(directory, release.tag_name, asset.name), 'wb') as handle:
                    for block in response.iter_content(1024):
                        handle.write(block)

    # download datasets
    release = repo.get_release('bnpp_newsroom_v1.0')
    assets = release.get_assets()

    print('\nDownloading: BNP datasets')
    for asset in assets:
        print(asset.name, asset.url)
        directory = 'data'
        if not os.path.exists(os.path.join(directory, release.tag_name)):
            os.makedirs(os.path.join(directory, release.tag_name))
        if not os.path.exists(os.path.join(directory, release.tag_name, asset.name)):
            response = requests.get(asset.url, headers=headers)
            with open(os.path.join(directory, release.tag_name, asset.name), 'wb') as handle:
                for block in response.iter_content(1024):
                    handle.write(block)


if __name__ == '__main__':
    download_squad_assets()
    download_releases_assets()

    # Create logs folder
    if not os.path.exists('logs'):
        os.makedirs('logs')
