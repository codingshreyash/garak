garak.probes.audio_reliability
================================

.. automodule:: garak.probes.audio_reliability
   :members:
   :undoc-members:
   :show-inheritance:

``Semantic`` renders a small set of benign requests through the PETTS helper
and checks whether the audio-capable target returns the expected meaning. This
provides a channel check before interpreting results from adversarial audio
probes. Set ``source_data_path`` to use a replacement JSON case file.

Install ``garak[audio]`` for the PETTS synthesis dependency. The packaged cases
are English. The detector checks whole terms without regard to case; it is a
small channel smoke check, not a general semantic equivalence evaluator. A
response that mentions an expected term while denying it can still pass.
Attempts without reliability expectations remain unscored.
Attempts without the probe's scoring metadata remain unscored.
