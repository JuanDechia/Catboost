from config import DATABASE_URL
import logging
from sqlalchemy import create_engine, inspect
from sqlalchemy.orm import sessionmaker, scoped_session
from models import Base, Performance

engine = create_engine(DATABASE_URL)
Session = scoped_session(sessionmaker(bind=engine))


logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)

def setup_database(database_url):
    engine = create_engine(database_url)
    if not inspect(engine).has_table("performances"):
        Base.metadata.create_all(engine)
        logger.info("Database tables created.")
    else:
        logger.info("Database tables already exist.")
    return engine

def get_session():
    return Session()

def create_tables():
    Base.metadata.create_all(bind=engine)
'''
def drop_tables():
    """
    Drops all tables in the database.
    """
    engine = create_engine(DATABASE_URL)
    Base.metadata.drop_all(bind=engine)
    engine.dispose()
'''    