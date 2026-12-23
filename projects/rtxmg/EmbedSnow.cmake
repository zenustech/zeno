execute_process(COMMAND "${BIN2C}" -st -c -n snowPtx "${PTX}"
  OUTPUT_FILE "${EMBEDDED}" COMMAND_ERROR_IS_FATAL ANY)
