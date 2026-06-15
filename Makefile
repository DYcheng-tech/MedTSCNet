PYTHON ?= python3
TRAIN_SCRIPT ?= train_model.py
TEST_SCRIPT ?= test_model.py
DATA_DIR ?= ~/
BATCH_SIZE ?= 64
EPOCHS ?= 100
SEED ?= 3396
GPU_USE ?= 6,7 # Used GPU index.
IMAGE_SIZE ?= 224
comma ?= ,
MASTER_PORT = 12355
count = $(words $(subst $(comma), ,$(1)))
N_GPU = $(call count,$(GPU_USE))
train_QaTa-COV19: LR ?= 6e-4
train_MosMedData: LR ?= 1e-3

.PHONY : clean help train_QaTa-COV19 train_MosMedData test_QaTa-COV19 test_MosMedData

help:
	@echo "Usage: make [target]"
	@echo "Targets:"
	@echo "  train_QaTa-COV19: train QaTa-COV19 dataset"
	@echo "  train_MosMedData: train MosMedData dataset"
	@echo "  test_QaTa-COV19: test QaTa-COV19 dataset"
	@echo "  test_MosMedData: test MosMedData dataset"
	@echo "  clean: clean results"


train_QaTa-COV19:
	MASTER_PORT=$(MASTER_PORT) CUDA_VISIBLE_DEVICES=$(GPU_USE) $(PYTHON) $(TRAIN_SCRIPT) \
	--epoch=${EPOCHS} \
    --n_gpu=${N_GPU} \
    --lr=${LR} \
    --batch_size=$(BATCH_SIZE) \
    --dataset_name=QaTa-COV19 \
    --seed=${SEED} \
	--image_size=$(IMAGE_SIZE)

train_MosMedData:
	MASTER_PORT=$(MASTER_PORT) CUDA_VISIBLE_DEVICES=$(GPU_USE) $(PYTHON) $(TRAIN_SCRIPT) \
	--epoch=${EPOCHS} \
    --n_gpu=${N_GPU} \
    --lr=${LR} \
    --batch_size=$(BATCH_SIZE) \
    --dataset_name=MosMedData \
    --seed=${SEED} \
	--num_workers=4 \
	--image_size=$(IMAGE_SIZE)

test_QaTa-COV19 :
	CUDA_VISIBLE_DEVICES=$(GPU_USE) $(PYTHON) $(TEST_SCRIPT) --image_size=$(IMAGE_SIZE) --batch_size=$(BATCH_SIZE) \
    --dataset_name=QaTa-COV19

test_MosMedData : 
	CUDA_VISIBLE_DEVICES=$(GPU_USE) $(PYTHON) $(TEST_SCRIPT) --image_size=$(IMAGE_SIZE) --batch_size=$(BATCH_SIZE) \
    --dataset_name=MosMedData

clean:
	rm -rf ./results

