#------------------------------------------------------------------------------------------
# Program name: ner.py
# Description:  Program used to run NER (Named Entity Recognition) experiments 
#
# Author:       Lewis Head
# Date:         22/12/2022
# Version:      1.0
#------------------------------------------------------------------------------------------

# Import neccessary modules
import os
import re
import time
import spacy #SpaCy NLP library

# Experiment set up fields
folder = 'testData' # Enter name of folder containing HTML files used for experiment
# Load the selected NER model (comment out the model not required )
nlp = spacy.load('en_core_web_sm')
#nlp = spacy.load('en_core_web_md')
lower_case = True # Set to true if text is to be all lower case - set to False for mixed case
selected_entity = 'PERSON'

# Initialise fields
output_file = 'ner.txt' # Results written to local text file
entity_ctr = 0 # Counter for entities found
start_time = time.time()

os.system('cls') # Clear screen

# Open the output file for writing
with open(output_file, 'w') as outfile:
    for filename in os.listdir(folder): # Loop through all files in selected folder
        # Only consider HTML files
        if filename.endswith('.html'):
            # Open the file for reading
            with open(os.path.join(folder, filename), 'r') as infile:
            # Read the contents of the file
                text = infile.read()
                # Clean up html file
                text = re.sub(r'<[^>]*>', '', text)
                text = re.sub("[0-9]|[.?!,:;\-(){}'\"]", "", text)
                text = text.replace('\\n', '')
                text = text.replace('—', '') # remove EM dash symbol
                text = re.sub(r'\s+', ' ', text)
                text = text.strip()
                words = text.split(' ')

                # Convert upper case to lower if required
                if lower_case:
                    text = text.lower()
        # Process the text with the spacy model
                doc = nlp(text)

        # Iterate over the named entities and output any recognised names to file
                for entity in doc.ents:
                    if entity.label_ == selected_entity:
                        outfile.write(entity.text + ';' + entity.label_ + '\n')
                        entity_ctr = entity_ctr + 1


end_time = time.time() # Stop timer

# Print information to terminal

print('\n')
print('Time taken: ' + str(round((end_time - start_time),4)) + ' seconds\n')
print('Persons found:', entity_ctr,'\n')
print('Refer to', output_file, 'for named entities of type ', selected_entity,'\n')
print('Program complete\n')

