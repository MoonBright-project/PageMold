#include <cstdio>
#include <cstring>
#include <iostream>
#include <string>

int main() {
    FILE* pipe = popen("dmesg 2>/dev/null", "r");
    if (!pipe) {
        std::cerr << "[SKIP] unable to execute dmesg\n";
        return 77;
    }

    std::string all;
    char buf[1024];
    while (fgets(buf, sizeof(buf), pipe) != nullptr) {
        all.append(buf);
    }
    int rc = pclose(pipe);
    if (rc != 0) {
        std::cerr << "[SKIP] dmesg command failed (rc=" << rc << ")\n";
        return 77;
    }

    if (all.empty()) {
        std::cerr << "[SKIP] dmesg output is empty (likely insufficient permission)\n";
        return 77;
    }

    // Gate on known fatal RM assert signatures seen in PageMold user-PGT path.
    if (all.find("nvAssertFailed") != std::string::npos &&
        (all.find("field_desc.h:311") != std::string::npos ||
         all.find("gmmu_fmt.h:387") != std::string::npos)) {
        std::cerr << "[FAIL] detected NVRM assert in dmesg (field_desc/gmmu)\n";
        return 1;
    }

    std::cout << "[PASS] no targeted NVRM assert found in dmesg\n";
    return 0;
}
