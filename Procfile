worker: pip install -e .
worker: (echo "from cdqa.utils.download import download_squad, download_model, download_bnpp_data" ; echo "download_bnpp_data(directory_path='./data'") ; echo "download_model('bert-squad_1.1', directory_path='./models')") | python
worker: export dataset_path = './data' && export reader_path = './models'
web: FLASK_APP=api.py flask run -h 0.0.0.0