#!/usr/bin/env bash
# usage: wait_then.sh "REGEX" cmd args...   -> wait until no process matches REGEX, then run cmd
PAT=$1; shift
while ps -eo args | grep -E -- "$PAT" | grep -v -E "grep|wait_then" | grep -q .; do sleep 60; done
exec "$@"
