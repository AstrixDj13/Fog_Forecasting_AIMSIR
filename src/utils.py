"""Target-label utilities for FogNet (ERA5 pipeline)."""
import numpy
import pandas


def to_categorical(y, num_classes=None):
    y = numpy.array(y, dtype='int')
    input_shape = y.shape
    if input_shape and input_shape[-1] == 1 and len(input_shape) > 1:
        input_shape = tuple(input_shape[:-1])
    y = y.ravel()
    if not num_classes:
        num_classes = numpy.max(y) + 1
    n = y.shape[0]
    categorical = numpy.zeros((n, num_classes), dtype=numpy.float32)
    categorical[numpy.arange(n), y] = 1
    output_shape = input_shape + (num_classes,)
    categorical = numpy.reshape(categorical, output_shape)
    return categorical


class targets():
    def __init__(self, targets_file_names, training_years, validation_years, testing_years, DEFAULT_TARGET_DIR_NAME, priority_calss):
        self.targets_file_names = targets_file_names
        self.DEFAULT_TARGET_DIR_NAME = DEFAULT_TARGET_DIR_NAME
        self.training_years   = training_years
        self.validation_years = validation_years
        self.testing_years    = testing_years
        self.priority_calss   = priority_calss

    def multiclass_target(self):

        training_targets   = pandas.DataFrame()
        validation_targets = pandas.DataFrame()
        testing_targets    = pandas.DataFrame()

        TRAIN_FRAMES = []
        for i in self.training_years:
            year_name = self.targets_file_names[i]
            file_name = self.DEFAULT_TARGET_DIR_NAME + year_name
            year_data = pandas.read_csv(file_name, header=0, sep=',')
            year_data = year_data['VIS_Cat']
            TRAIN_FRAMES.append(year_data)
        training_targets = pandas.concat(TRAIN_FRAMES)
        #print(training_targets.shape)
        categorical_training_targets   = to_categorical(training_targets)
        #print(categorical_training_targets.shape)


        VALID_FRAMES = []
        for j in self.validation_years:
            year_name = self.targets_file_names[j]
            file_name = self.DEFAULT_TARGET_DIR_NAME + year_name
            year_data = pandas.read_csv(file_name, header=0, sep=',')
            year_data = year_data['VIS_Cat']
            VALID_FRAMES.append(year_data)
        validation_targets = pandas.concat(VALID_FRAMES)
        #print(validation_targets.shape)
        categorical_validation_targets = to_categorical(validation_targets)
        #print(categorical_validation_targets.shape)

        TEST_FRAMES = []
        for k in self.testing_years:
            year_name = self.targets_file_names[k]
            file_name = self.DEFAULT_TARGET_DIR_NAME + year_name
            year_data = pandas.read_csv(file_name, header=0, sep=',')
            year_data = year_data['VIS_Cat']
            TEST_FRAMES.append(year_data)
        testing_targets = pandas.concat(TEST_FRAMES)
        #print(testing_targets.shape)
        categorical_testing_targets    = to_categorical(testing_targets)
        #print(categorical_testing_targets.shape)

        return [training_targets, categorical_training_targets,
        validation_targets, categorical_validation_targets,
        testing_targets, categorical_testing_targets]



    def binary_target(self):

        training_targets   = pandas.DataFrame()
        validation_targets = pandas.DataFrame()
        testing_targets    = pandas.DataFrame()

        TRAIN_FRAMES = []
        for i in self.training_years:
            year_name = self.targets_file_names[i]
            file_name = self.DEFAULT_TARGET_DIR_NAME + year_name
            year_data = pandas.read_csv(file_name, header=0, sep=',')
            year_data = year_data['VIS_Cat']
            TRAIN_FRAMES.append(year_data)
        training_targets = pandas.concat(TRAIN_FRAMES)
        #print(training_targets.shape)

        VALID_FRAMES = []
        for j in self.validation_years:
            year_name = self.targets_file_names[j]
            file_name = self.DEFAULT_TARGET_DIR_NAME + year_name
            year_data = pandas.read_csv(file_name, header=0, sep=',')
            year_data = year_data['VIS_Cat']
            VALID_FRAMES.append(year_data)
        validation_targets = pandas.concat(VALID_FRAMES)
        #print(validation_targets.shape)

        TEST_FRAMES = []
        for k in self.testing_years:
            year_name = self.targets_file_names[k]
            file_name = self.DEFAULT_TARGET_DIR_NAME + year_name
            year_data = pandas.read_csv(file_name, header=0, sep=',')
            year_data = year_data['VIS_Cat']
            TEST_FRAMES.append(year_data)
        testing_targets = pandas.concat(TEST_FRAMES)
        #print(testing_targets.head())
        #print(testing_targets.shape)


        training_binary_targets, validation_binary_targets, testing_binary_targets = target_converter(
            training_targets, validation_targets, testing_targets, self.priority_calss)
        #print(numpy.count_nonzero(training_binary_targets == 1, axis = 0))
        categorical_training_targets   = to_categorical(training_binary_targets)
        categorical_validation_targets = to_categorical(validation_binary_targets)
        categorical_testing_targets    = to_categorical(testing_binary_targets)


        return  [training_binary_targets, categorical_training_targets,
        validation_binary_targets, categorical_validation_targets,
        testing_binary_targets, categorical_testing_targets]


def target_converter(training_csv, validation_csv, testing_csv, priority_calss):
    training_csv_file    = binary_target_convert(training_csv, priority_calss)
    validation_csv_file  = binary_target_convert(validation_csv, priority_calss)
    testing_csv_file     = binary_target_convert(testing_csv, priority_calss)

    return training_csv_file, validation_csv_file, testing_csv_file



def binary_target_convert(data, priority_calss):

    if priority_calss == 0:
        data = data.replace(0, 0)
        data = data.replace(1, 1)
        data = data.replace(2, 1)
        data = data.replace(3, 1)
        data = data.replace(4, 1)

    elif priority_calss == 1:
        data = data.replace(0, 0)
        data = data.replace(1, 0)
        data = data.replace(2, 1)
        data = data.replace(3, 1)
        data = data.replace(4, 1)
    elif priority_calss == 2:
        data = data.replace(0, 0)
        data = data.replace(1, 0)
        data = data.replace(2, 0)
        data = data.replace(3, 1)
        data = data.replace(4, 1)
    elif priority_calss == 3:
        data = data.replace(0, 0)
        data = data.replace(1, 0)
        data = data.replace(2, 0)
        data = data.replace(3, 0)
        data = data.replace(4, 1)
    elif priority_calss == 4:
        data = data.replace(0, 1)
        data = data.replace(2, 1)
        data = data.replace(3, 1)
        data = data.replace(4, 0)


    return data
