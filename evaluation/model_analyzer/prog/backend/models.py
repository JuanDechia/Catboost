from sqlalchemy import Column, Integer, String, Float, ForeignKey
from sqlalchemy.orm import relationship
from sqlalchemy.ext.declarative import declarative_base

Base = declarative_base()

class Performance(Base):
    __tablename__ = 'performances'

    id = Column(Integer, primary_key=True)
    file_name = Column(String)
    file_path = Column(String)
    param_file_path = Column(String)
    study_name = Column(String)  # New column
    trial_number = Column(Integer)  # New column
    unique_identifier = Column(String, unique=True)  # New column
    thresholds = relationship('Threshold', back_populates='performance')

class Threshold(Base):
    __tablename__ = 'thresholds'

    id = Column(Integer, primary_key=True)
    performance_id = Column(Integer, ForeignKey('performances.id'))
    num_trades = Column(Integer)
    threshold_value = Column(Float)
    accuracy = Column(Float)
    recall = Column(Float)
    plot_id = Column(Integer, ForeignKey('plots.id'))  # Add this line
    performance = relationship('Performance', back_populates='thresholds')
    plot = relationship('Plot', back_populates='thresholds')

class Plot(Base):
    __tablename__ = 'plots'

    id = Column(Integer, primary_key=True)
    file_name = Column(String)
    file_path = Column(String)
    param_file_path = Column(String)
    plot_file_path = Column(String)
    threshold = Column(Float)
    direction = Column(String)
    thresholds = relationship('Threshold', back_populates='plot')
