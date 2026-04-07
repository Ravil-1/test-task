import configparser
from .utils import get_root_path

class Config:
    def __init__(self, path_conf = f'{get_root_path()}/solution/config.ini'):
        self._config = configparser.ConfigParser()
        self.path_conf = path_conf
        self.res_read =self._config.read(path_conf)
    
    @property
    def config(self):
        if not self.res_read:
            raise Exception(f'_ file "{self.path_conf}" not found')
        return self._config
    
    
config = Config()


