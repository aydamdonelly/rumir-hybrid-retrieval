import logging
import requests
import zipfile
import os
import tempfile
from typing import Dict, Optional
from pathlib import Path

from beir import util

from ..config import get_config

logger = logging.getLogger(__name__)


class DatasetDownloader:
    
    # Alternative download URLs for datasets that might need special handling
    ALTERNATIVE_URLS = {
        "trec-news": "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/trec-news.zip",
        "climate-fever": "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/climate-fever.zip"
    }
    
    def __init__(self, data_dir: Optional[Path] = None):
        config = get_config()
        self.data_dir = data_dir or config.directories.datasets
        self.data_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"DatasetDownloader initialized with data_dir: {self.data_dir}")
    
    def download_dataset(self, beir_name: str, force_redownload: bool = False) -> Path:
        dataset_path = self.data_dir / beir_name
        
        # Check if dataset already exists
        if dataset_path.exists() and not force_redownload:
            logger.info(f"Dataset {beir_name} already exists at {dataset_path}")
            return dataset_path
        
        if force_redownload and dataset_path.exists():
            logger.info(f"Force redownloading {beir_name}, removing existing directory")
            import shutil
            shutil.rmtree(dataset_path)
        
        logger.info(f"Downloading dataset: {beir_name}")
        
        # Try robust custom download first for problematic datasets
        if beir_name in ["climate-fever", "signal1m", "robust04"]:
            if self._try_robust_download(beir_name):
                logger.info(f"Successfully downloaded {beir_name} via robust method")
                return dataset_path
        
        # Try standard BEIR download
        if self._try_standard_download(beir_name):
            logger.info(f"Successfully downloaded {beir_name} via standard method")
            return dataset_path
        
        # Try alternative download methods
        if self._try_alternative_download(beir_name):
            logger.info(f"Successfully downloaded {beir_name} via alternative method")
            return dataset_path
        
        # If all methods fail, raise error
        raise RuntimeError(f"Failed to download dataset {beir_name} using all available methods")
    
    def _try_robust_download(self, beir_name: str) -> bool:
        try:
            dataset_url = f"https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{beir_name}.zip"
            logger.info(f"Attempting robust download for {beir_name} from {dataset_url}")
            
            # Download to temporary file first
            with tempfile.NamedTemporaryFile(delete=False, suffix='.zip') as temp_file:
                temp_path = temp_file.name
                
                # Use requests with streaming for large files
                response = requests.get(dataset_url, stream=True, timeout=(30, 300))
                response.raise_for_status()
                
                total_size = int(response.headers.get('content-length', 0))
                downloaded = 0
                
                logger.info(f"Downloading {beir_name} ({total_size / (1024*1024):.1f} MB)...")
                
                for chunk in response.iter_content(chunk_size=8192):
                    if chunk:
                        temp_file.write(chunk)
                        downloaded += len(chunk)
                        
                        # Log progress every 100MB
                        if downloaded % (100 * 1024 * 1024) == 0:
                            progress = (downloaded / total_size * 100) if total_size > 0 else 0
                            logger.info(f"Downloaded {downloaded / (1024*1024):.1f} MB ({progress:.1f}%)")
                
                temp_file.flush()
                logger.info(f"Download completed. Verifying zip file...")
                
                # Verify the zip file
                try:
                    with zipfile.ZipFile(temp_path, 'r') as zip_ref:
                        zip_ref.testzip()  # This will raise an exception if the zip is corrupted
                    logger.info(f"Zip file verification successful")
                except zipfile.BadZipFile as e:
                    logger.error(f"Downloaded file is not a valid zip: {e}")
                    os.unlink(temp_path)
                    return False
                
                # Extract to destination
                dataset_path = self.data_dir / beir_name
                if dataset_path.exists():
                    import shutil
                    shutil.rmtree(dataset_path)
                
                logger.info(f"Extracting to {dataset_path}...")
                with zipfile.ZipFile(temp_path, 'r') as zip_ref:
                    zip_ref.extractall(str(self.data_dir))
                
                # Clean up temp file
                os.unlink(temp_path)
                
                logger.info(f"Successfully extracted dataset to {dataset_path}")
                return True
                
        except Exception as e:
            logger.error(f"Robust download failed for {beir_name}: {e}")
            # Clean up temp file if it exists
            if 'temp_path' in locals() and os.path.exists(temp_path):
                os.unlink(temp_path)
            return False
    
    def _try_standard_download(self, beir_name: str) -> bool:
        try:
            dataset_url = f"https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{beir_name}.zip"
            data_path = util.download_and_unzip(dataset_url, str(self.data_dir))
            logger.info(f"Downloaded to: {data_path}")
            return True
        except Exception as e:
            logger.warning(f"Standard download failed for {beir_name}: {e}")
            return False
    
    def _try_alternative_download(self, beir_name: str) -> bool:
        logger.info(f"Attempting alternative download for {beir_name}")
        
        if beir_name in self.ALTERNATIVE_URLS:
            try:
                data_path = util.download_and_unzip(self.ALTERNATIVE_URLS[beir_name], str(self.data_dir))
                logger.info(f"Alternative download successful: {data_path}")
                return True
            except Exception as e:
                logger.error(f"Alternative download failed for {beir_name}: {e}")
        else:
            logger.warning(f"No alternative download URL available for {beir_name}")
        
        return False
    
    def is_dataset_downloaded(self, beir_name: str) -> bool:
        dataset_path = self.data_dir / beir_name
        return dataset_path.exists()
    
    def get_dataset_path(self, beir_name: str) -> Path:
        return self.data_dir / beir_name
    
    def list_downloaded_datasets(self) -> list[str]:
        if not self.data_dir.exists():
            return []
        
        downloaded = []
        for item in self.data_dir.iterdir():
            if item.is_dir():
                if self._is_valid_beir_dataset(item):
                    downloaded.append(item.name)
        
        return downloaded
    
    def _is_valid_beir_dataset(self, dataset_path: Path) -> bool:
        required_files = ["corpus.jsonl", "queries.jsonl"]
        
        for required_file in required_files:
            if not (dataset_path / required_file).exists():
                return False
        
        # Check for at least one qrels file
        qrels_files = list(dataset_path.glob("qrels/*.tsv"))
        if not qrels_files:
            # Some datasets might have qrels in the root directory
            qrels_files = list(dataset_path.glob("qrels.*.tsv"))
        
        return len(qrels_files) > 0
    
    def get_download_info(self, beir_name: str) -> Dict[str, str]:
        dataset_path = self.get_dataset_path(beir_name)
        
        info = {
            "dataset_name": beir_name,
            "dataset_path": str(dataset_path),
            "is_downloaded": self.is_dataset_downloaded(beir_name),
            "standard_url": f"https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{beir_name}.zip",
            "has_alternative_url": beir_name in self.ALTERNATIVE_URLS
        }
        
        if beir_name in self.ALTERNATIVE_URLS:
            info["alternative_url"] = self.ALTERNATIVE_URLS[beir_name]
        
        return info