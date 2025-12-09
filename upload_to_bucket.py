import boto3
from botocore.client import Config
import os

bucket_name = 'beir-embeddings-adamkahirov'
local_results_dir = './results'

aws_access_key = '9eea189b9f464d12a8ca54e82b84a884'
aws_secret_key = '47e8b6924c2bfa9de7de6d8e2a36dddf0403113534a35d5c'
endpoint_url = 'https://s3.us-east.cloud-object-storage.appdomain.cloud/'

# Use a config to force V2 signature
config = Config(signature_version='s3v4')

s3_client = boto3.client(
    's3',
    aws_access_key_id=aws_access_key,
    aws_secret_access_key=aws_secret_key,
    endpoint_url=endpoint_url,
    config=config  # Add the config here
)

datasets = ['fiqa']

for dataset in datasets:
    dataset_folder = os.path.join(local_results_dir, dataset)

    if os.path.exists(dataset_folder):
        print(f'\n:file_folder: Uploading {dataset}...')

        for filename in os.listdir(dataset_folder):
            local_file_path = os.path.join(dataset_folder, filename)
            s3_key = f'datasets/{dataset}/{filename}'

            try:
                s3_client.upload_file(local_file_path, bucket_name, s3_key)
                file_size = os.path.getsize(local_file_path) / (1024 * 1024)
                print(f'{filename} uploaded successfully ({file_size:.1f}MB)')

            except Exception as e:
                print(f'Failed to upload {filename}: {e}')
    else:
        print(f'Dataset folder not found: {dataset_folder}')

print('Upload complete!')
