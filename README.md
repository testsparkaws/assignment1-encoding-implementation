# assignment1-encoding-implementation
assignment1-encoding-implementation


############## ultimateds20_venv #########

mkdir env
cd env 
uv python install 3.12

uv venv --python 3.12 

.venv\Scripts\activate.bat

uv init --name env  

# Install multiple packages
uv add numpy pandas openpyxl matplotlib ipykernel

# Install from requirements.txt
uv add -r E:\GEN_AI\assignments\assignment1-encoding-implementation\text-processing-pipeline\requirements.txt

pip list 

uv run pip freeze > requirements.txt 



#### RUN 