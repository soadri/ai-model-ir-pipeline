"""사용자 코드 격리 실행용 작업 프로세스 — server.services.custom_convert.run_isolated가 실행한다."""
import sys

from server.services.custom_convert import worker_main

if __name__ == "__main__":
    sys.exit(worker_main())
