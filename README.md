## Information Retrieval Assignment 002

Individual Experimental Project: Search Experiments

This program is an information retrieval system using the vector space / tf*idf model, that allows users to search a corpus of documents and retrieve relevant results. It includes various options for preprocessing the documents, such as removing stop words, stemming,
lemmatization, as well as the ability to implement differential weighting for titles.

NOTE: All experiment results can be found in the "Experiment Query Results" Folder. Once you open this folder, choose an experiment you want results for, and open the corresponding labelled folder.
You can then find the result output text file for each query, one through ten.

## Requirements

This project has been developed using Python 3.10.9

The following external python modules are required:
- BeautifulSoup4 (pip install beautifulsoup4)
- NLTK (pip install nltk)
- SpaCy (pip install spacy [Only required if you want to carry out NER experiments])

You will also need the utils.py file in order to run this program. This program contains additional modules coded by me for use in the main.py program.
This file will need to be in the same directory as main.py.


## Customisations

There are a number of customisations able to be modified for this system. They include:
- Stop Words
- Stemming
- Lemmatisation
- Differential Weighting
- Query Expansion
- Ranking Display Limits


##  Usage

To run the program, first choose what experiments you want to run. You can do this by modifying the booleans variables at the top of the program to enable or disable the corresponding preprocessing steps.

Please note, only one of stemming and lemmatisation should be enabled at any one time.

Then, you will need to choose a folder of html documents that you want to use as the corpus. You can then run the following command to execute the program:

python3 main.py ./path of html documents folder/

You will need to remove 'path of html documents folder' and input your own directory, e.g ueapeople, which would look like this:

python3 main.py ./ueapeople/


Once the program has built the necessary files, which should take around a minute, enter a search query when prompted, and the program will return a list of relevant documents, ranked from most to least relevant.
If you have Ranking Display limits enabled, then only the Top 10 results will be shown. The output will be shown in the console, and a text file, "ranking??.txt" will be created in the same directory that main.py
is stored in.

NER.py is a program written by me in order to evaluate the suitability of using NER in my IR system. Instructions on how to run this standalone program can be found within comments in the python file.


## Author

- Lewis Head (100375072)