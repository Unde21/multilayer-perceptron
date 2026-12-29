VENV		= .venv
PYTHON		= $(VENV)/bin/python3
SYS_PYTHON	?= $(firstword $(foreach v,3.13 3.12,\
				 $(shell command -v python$(v) 2>/dev/null)) python3)

DATA		= datasets/data.csv
TRAIN		= datasets/data_train.csv
VALID		= datasets/data_valid.csv

RATIO			?=
SEED			?=
BATCH			?=
LEARNING_RATE	?=
EPOCHS			?=
LAYER			?=
ACTIVATION		?=
MODEL			?=
VERBOSE			?=
PATIENCE		?=
MIN_DELTA		?=
METRICS			?=
OPTIMIZER		?=


SPLIT_ARGS	= $(if $(RATIO), --ratio $(RATIO)) \
			  $(if $(SEED), --seed $(SEED))

TRAIN_ARGS	= $(if $(BATCH), --batch $(BATCH)) \
			  $(if $(SEED), --seed $(SEED)) \
			  $(if $(LEARNING_RATE), --learning_rate $(LEARNING_RATE)) \
			  $(if $(EPOCHS), --epochs $(EPOCHS)) \
			  $(if $(LAYER), --layer $(LAYER)) \
			  $(if $(ACTIVATION), --activation $(ACTIVATION)) \
			  $(if $(MODEL), --model $(MODEL)) \
			  $(if $(PATIENCE), --patience $(PATIENCE)) \
			  $(if $(MIN_DELTA), --min_delta $(MIN_DELTA)) \
			  $(if $(METRICS), --metrics $(METRICS)) \
			  $(if $(OPTIMIZER), --optimizer $(OPTIMIZER))

PREDICT_ARGS =	$(if $(MODEL), --model $(MODEL)) \
				$(if $(VERBOSE), --verbose)


all: install

$(VENV): requirements.txt
	@$(SYS_PYTHON) -c "import sys; sys.exit(sys.version_info < (3, 12))" || \
		{ echo "Error: Python 3.12 or later is required (numpy)," \
		"try: make install SYS_PYTHON=/path/to/python3.12"; exit 1; }
	$(SYS_PYTHON) -m venv $(VENV)
	$(PYTHON) -m pip install -q -r requirements.txt
	touch $(VENV)

install: $(VENV)

split: $(VENV)
	$(PYTHON) split_dataset.py $(DATA) $(SPLIT_ARGS)


train: $(VENV)
	$(PYTHON) train.py $(TRAIN) $(VALID) $(TRAIN_ARGS)

gradient_check: $(VENV)
	$(PYTHON) gradient_check.py

predict: $(VENV)
	$(PYTHON) predict.py $(VALID) $(PREDICT_ARGS)

compare: $(VENV)
	$(PYTHON) compare.py $(METRICS)


clean:
	find . -name "__pycache__" -type d -prune -exec rm -rf {} +
	rm -rf $(VALID) $(TRAIN)


fclean: clean
	rm -rf $(VENV)

lint: $(VENV)
	$(PYTHON) -m flake8 --exclude=$(VENV),datasets .

re: fclean all

help:
	@echo "Targets:"
	@echo "  make install         create the virtual environment and install dependencies"
	@echo "  make split           split $(DATA) into a training and a validation set"
	@echo "  make train           train the multilayer perceptron"
	@echo "  make gradient_check  check the backpropagation against numerical gradients"
	@echo "  make predict         evaluate the saved model on $(VALID)"
	@echo "  make compare         plot several trainings on the same graph"
	@echo "  make lint            check code style with flake8"
	@echo "  make clean           remove caches and generated datasets"
	@echo "  make fclean          clean + remove the virtual environment"
	@echo "  make re              fclean + install"
	@echo ""
	@echo "Options (passed as VARIABLE=value):"
	@echo "  install SYS_PYTHON      (Python 3.12 or later)"
	@echo "  split   RATIO SEED"
	@echo "  train   BATCH SEED LEARNING_RATE EPOCHS LAYER ACTIVATION MODEL"
	@echo "          PATIENCE MIN_DELTA METRICS OPTIMIZER"
	@echo "  predict MODEL VERBOSE"
	@echo "  compare METRICS"
	@echo ""
	@echo "Examples:"
	@echo "  make split RATIO=0.75 SEED=42"
	@echo "  make train BATCH=8 EPOCHS=100 LEARNING_RATE=0.03 SEED=42"
	@echo "  make train LAYER=\"24 24 24\"   (quotes needed for several layers)"
	@echo "  make train ACTIVATION=sigmoid BATCH=8"
	@echo "  make train MODEL=./sigmoid_model.json ACTIVATION=sigmoid"
	@echo "  make train EPOCHS=1000 PATIENCE=10   (early stopping)"
	@echo "  make train EPOCHS=1000 PATIENCE=10 MIN_DELTA=0.001"
	@echo "  make train OPTIMIZER=adam PATIENCE=15"
	@echo "  make train METRICS=./relu_metrics.json   (new file, never overwritten)"
	@echo "  make predict VERBOSE=1      (print the prediction of each patient)"
	@echo "  make predict MODEL=./sigmoid_model.json"
	@echo "  make compare METRICS=\"relu_metrics.json sigmoid_metrics.json\""
	@echo "  make install SYS_PYTHON=python3.12"
	@echo ""
	@echo "Details of each option:"
	@echo "  make help-split      full help of split_dataset.py"
	@echo "  make help-train      full help of train.py"
	@echo "  make help-predict    full help of predict.py"
	@echo "  make help-compare    full help of compare.py"

help-split: $(VENV)
	@$(PYTHON) split_dataset.py --help

help-train: $(VENV)
	@$(PYTHON) train.py --help

help-predict: $(VENV)
	@$(PYTHON) predict.py --help

help-compare: $(VENV)
	@$(PYTHON) compare.py --help


.PHONY: all install lint split train predict clean fclean re \
		help help-split help-train help-predict gradient_check \
		compare help-compare
