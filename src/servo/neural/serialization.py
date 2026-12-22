"""Read older checkpoints and local training records under their original names."""
import pickle


def register_serializable(cls):
    """Keep old Keras checkpoints readable and write new ones under servo."""
    from keras import saving

    saving.get_custom_objects()[f'patchwork>{cls.__name__}'] = cls
    return saving.register_keras_serializable(package='servo')(cls)


class _TrainingUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module.startswith('patchwork_automaton.'):
            module = 'servo.' + module.removeprefix('patchwork_automaton.')
        if module == 'servo.neural.training' and name == 'Sample':
            # The original training module also imports TensorFlow.
            module = 'servo.neural.rollout_records'
        return super().find_class(module, name)


def load_record(stream):
    """Load a trusted local pickle. Network rollouts use a separate allowlist."""
    return _TrainingUnpickler(stream).load()
