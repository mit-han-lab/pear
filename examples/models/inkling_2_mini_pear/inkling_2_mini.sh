# shellcheck shell=bash disable=SC2034
# Sourced, not run: Inkling 2 Mini on Tinker for a recipe. Tinker serves and trains the model: a run needs no GPU. It
# gets the model's arguments of every run (MODEL_ARGS) and the tokens of the longest sequence its training takes
# (MAX_CONTEXT).

# The model's Tinker ID, which sets what a run may use of the service: thinkingmachines/Inkling-2-Mini:peft:65536:free
# is free within the service's rate limits, sequences of 64K tokens; thinkingmachines/Inkling-2-Mini is paid, 64K;
# thinkingmachines/Inkling-2-Mini:peft:262144 is paid, 256K
TINKER_MODEL=${TINKER_MODEL:-thinkingmachines/Inkling-2-Mini}
# the model's thinking effort, from 0 up to but excluding 1: more of it is more reasoning a turn, and a longer episode
EFFORT=${EFFORT:-0.9}

case "$TINKER_MODEL" in
  *:peft:262144) MAX_CONTEXT=262144 ;;
  *) MAX_CONTEXT=65536 ;;
esac

MODEL_ARGS=(
  model.name="$TINKER_MODEL"
  model.max_context="$MAX_CONTEXT"
  # the cookbook's renderer of the model writes the effort into every prompt
  "+model.render_kwargs.effort=$EFFORT"
)
