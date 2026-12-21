#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <algorithm>
#include <array>
#include <filesystem>
#include <string>
#include <system_error>
#include <vector>

namespace fs = std::filesystem;

namespace {

std::wstring environmentValue(const wchar_t* name) {
    const DWORD needed = GetEnvironmentVariableW(name, nullptr, 0);
    if (needed == 0) return {};
    std::vector<wchar_t> buffer(needed);
    const DWORD written = GetEnvironmentVariableW(name, buffer.data(), needed);
    if (written == 0 || written >= needed) return {};
    return std::wstring(buffer.data(), written);
}

bool setEnvironmentValue(const wchar_t* name, const std::wstring& value) {
    return SetEnvironmentVariableW(name, value.c_str()) != FALSE;
}

fs::path applicationDirectory() {
    std::vector<wchar_t> buffer(32768);
    const DWORD length = GetModuleFileNameW(nullptr, buffer.data(),
                                            static_cast<DWORD>(buffer.size()));
    if (length == 0 || length >= buffer.size()) return {};
    return fs::path(std::wstring(buffer.data(), length)).parent_path();
}

bool isFile(const fs::path& path) {
    std::error_code error;
    return fs::is_regular_file(path, error) && !error;
}

bool isHipSdkRoot(const fs::path& root) {
    return isFile(root / L"bin" / L"rocblas.dll") &&
           isFile(root / L"bin" / L"hipblaslt.dll");
}

fs::path findHipSdkRoot() {
    const std::array<const wchar_t*, 2> environmentNames{L"HIP_PATH", L"ROCM_PATH"};
    for (const wchar_t* name : environmentNames) {
        const std::wstring value = environmentValue(name);
        if (!value.empty()) {
            fs::path candidate(value);
            if (isHipSdkRoot(candidate)) return candidate;
        }
    }

    const std::wstring programFiles = environmentValue(L"ProgramFiles");
    if (programFiles.empty()) return {};

    const fs::path rocmDirectory = fs::path(programFiles) / L"AMD" / L"ROCm";
    std::error_code error;
    if (!fs::is_directory(rocmDirectory, error) || error) return {};

    std::vector<fs::path> candidates;
    for (fs::directory_iterator it(rocmDirectory, error), end;
         !error && it != end; it.increment(error)) {
        if (it->is_directory(error)) candidates.push_back(it->path());
    }
    std::sort(candidates.begin(), candidates.end(),
              [](const fs::path& left, const fs::path& right) {
                  return left.filename().wstring() > right.filename().wstring();
              });

    for (const fs::path& candidate : candidates) {
        if (isHipSdkRoot(candidate)) return candidate;
    }
    return {};
}

bool preserveOriginalIfNeeded(const fs::path& destination,
                              const fs::path& backupDirectory,
                              std::vector<fs::path>& movedOriginals) {
    if (!isFile(destination)) return true;

    const fs::path backup = backupDirectory / destination.filename();
    if (isFile(backup)) return true;

    if (!MoveFileExW(destination.c_str(), backup.c_str(), MOVEFILE_REPLACE_EXISTING)) {
        return false;
    }
    movedOriginals.push_back(destination);
    return true;
}

void restoreMovedOriginals(const fs::path& backupDirectory,
                           const std::vector<fs::path>& movedOriginals) {
    for (auto it = movedOriginals.rbegin(); it != movedOriginals.rend(); ++it) {
        const fs::path backup = backupDirectory / it->filename();
        DeleteFileW(it->c_str());
        MoveFileExW(backup.c_str(), it->c_str(), MOVEFILE_REPLACE_EXISTING);
    }
}

bool stageZludaRuntime(const fs::path& appDirectory,
                       const fs::path& zludaDirectory,
                       std::wstring* errorMessage) {
    const fs::path backupDirectory =
        appDirectory / L"gpu-runtime" / L"original-cuda-dlls";

    std::error_code error;
    fs::create_directories(backupDirectory, error);
    if (error) {
        if (errorMessage) *errorMessage = L"Не удалось создать папку резервных копий GPU-библиотек.";
        return false;
    }

    const std::array<const wchar_t*, 3> required{
        L"nvcuda.dll", L"cublas64_11.dll", L"cublasLt64_11.dll"
    };
    for (const wchar_t* name : required) {
        if (!isFile(zludaDirectory / name)) {
            if (errorMessage) {
                *errorMessage = std::wstring(L"В комплекте GPU не найден файл ") + name + L".";
            }
            return false;
        }
    }

    std::vector<std::wstring> files{
        L"nvcuda.dll", L"nvml.dll", L"zluda_redirect.dll",
        L"zluda_precompile.exe", L"nvcudart_hybrid64.dll",
        L"cufft64_10.dll", L"cufft64_11.dll", L"cufft64_12.dll",
        L"cusparse64_10.dll", L"cusparse64_11.dll", L"cusparse64_12.dll"
    };
    for (const wchar_t* version : {L"11", L"12", L"13"}) {
        files.push_back(std::wstring(L"cublas64_") + version + L".dll");
        files.push_back(std::wstring(L"cublasLt64_") + version + L".dll");
    }

    std::vector<fs::path> movedOriginals;
    for (const std::wstring& name : files) {
        const fs::path source = zludaDirectory / name;
        if (!isFile(source)) continue;

        const fs::path destination = appDirectory / name;
        if (!preserveOriginalIfNeeded(destination, backupDirectory, movedOriginals)) {
            restoreMovedOriginals(backupDirectory, movedOriginals);
            if (errorMessage) *errorMessage = L"Не удалось сохранить исходную библиотеку " + name + L".";
            return false;
        }
        if (!CopyFileW(source.c_str(), destination.c_str(), FALSE)) {
            restoreMovedOriginals(backupDirectory, movedOriginals);
            if (errorMessage) *errorMessage = L"Не удалось подготовить GPU-библиотеку " + name + L".";
            return false;
        }

        if (name.rfind(L"cublas64_", 0) == 0 ||
            name.rfind(L"cublasLt64_", 0) == 0) {
            const std::wstring fallbackName =
                name.substr(0, name.size() - 4) + L"_zluda.dll";
            const fs::path fallbackDestination = appDirectory / fallbackName;
            if (!preserveOriginalIfNeeded(fallbackDestination, backupDirectory, movedOriginals) ||
                !CopyFileW(source.c_str(), fallbackDestination.c_str(), FALSE)) {
                restoreMovedOriginals(backupDirectory, movedOriginals);
                if (errorMessage) *errorMessage = L"Не удалось подготовить резервную BLAS-библиотеку " + fallbackName + L".";
                return false;
            }
        }
    }
    return true;
}

std::wstring quoteArgument(const std::wstring& value) {
    // All launcher-supplied arguments are absolute file paths, so quoting the
    // path is sufficient and avoids shell interpretation entirely.
    return L"\"" + value + L"\"";
}

bool startProcess(const fs::path& executable,
                  const std::wstring& commandLine,
                  const fs::path& workingDirectory,
                  PROCESS_INFORMATION* processInfo) {
    STARTUPINFOW startupInfo{};
    startupInfo.cb = sizeof(startupInfo);
    std::vector<wchar_t> mutableCommand(commandLine.begin(), commandLine.end());
    mutableCommand.push_back(L'\0');

    PROCESS_INFORMATION info{};
    const BOOL created = CreateProcessW(
        executable.c_str(),
        mutableCommand.data(),
        nullptr,
        nullptr,
        FALSE,
        0,
        nullptr,
        workingDirectory.c_str(),
        &startupInfo,
        &info);
    if (!created) return false;

    if (processInfo) {
        *processInfo = info;
    } else {
        CloseHandle(info.hThread);
        CloseHandle(info.hProcess);
    }
    return true;
}

int launchCoreDirectly(const fs::path& coreExecutable,
                       const fs::path& appDirectory) {
    if (!isFile(coreExecutable)) {
        MessageBoxW(nullptr, L"Не найден файл BRO_AI_Core.exe.",
                    L"BRO AI", MB_OK | MB_ICONERROR);
        return 2;
    }

    PROCESS_INFORMATION processInfo{};
    const std::wstring commandLine = quoteArgument(coreExecutable.wstring());
    if (!startProcess(coreExecutable, commandLine, appDirectory, &processInfo)) {
        const DWORD code = GetLastError();
        MessageBoxW(nullptr,
                    (L"Не удалось запустить BRO AI. Код Windows: " +
                     std::to_wstring(code)).c_str(),
                    L"BRO AI", MB_OK | MB_ICONERROR);
        return 3;
    }
    CloseHandle(processInfo.hThread);
    CloseHandle(processInfo.hProcess);
    return 0;
}

void prependPath(const std::vector<fs::path>& paths) {
    std::wstring combined;
    for (const fs::path& path : paths) {
        if (path.empty()) continue;
        if (!combined.empty()) combined += L";";
        combined += path.wstring();
    }
    const std::wstring oldPath = environmentValue(L"PATH");
    if (!oldPath.empty()) combined += L";" + oldPath;
    setEnvironmentValue(L"PATH", combined);
}

int runLauncher(bool gpuSmokeTest) {
    const fs::path appDirectory = applicationDirectory();
    if (appDirectory.empty()) {
        MessageBoxW(nullptr, L"Не удалось определить папку BRO AI.",
                    L"BRO AI", MB_OK | MB_ICONERROR);
        return 1;
    }

    const fs::path targetExecutable = appDirectory /
        (gpuSmokeTest ? L"BRO_AI_GPU_Smoke.exe" : L"BRO_AI_Core.exe");
    if (!isFile(targetExecutable)) {
        MessageBoxW(nullptr,
                    gpuSmokeTest
                        ? L"Не найден BRO_AI_GPU_Smoke.exe. Проверь целостность тестового пакета."
                        : L"Не найден BRO_AI_Core.exe. Проверь целостность установки BRO AI.",
                    L"BRO AI", MB_OK | MB_ICONERROR);
        return 2;
    }

    const fs::path zludaDirectory = appDirectory / L"gpu-runtime" / L"zluda";
    const fs::path zludaExecutable = zludaDirectory / L"zluda.exe";

    // A package without the bundled ZLUDA runtime is the normal CPU build.
    if (!isFile(zludaExecutable)) {
        if (gpuSmokeTest) {
            MessageBoxW(nullptr,
                        L"GPU-тест остановлен: в пакете не найден ZLUDA runtime. CPU-тест вместо GPU запускаться не будет.",
                        L"BRO AI GPU test", MB_OK | MB_ICONERROR);
            return 3;
        }
        return launchCoreDirectly(targetExecutable, appDirectory);
    }

    const fs::path hipRoot = findHipSdkRoot();
    if (hipRoot.empty()) {
        if (gpuSmokeTest) {
            MessageBoxW(nullptr,
                        L"GPU-тест остановлен: AMD HIP SDK не найден. CPU-тест вместо GPU запускаться не будет.",
                        L"BRO AI GPU test", MB_OK | MB_ICONERROR);
            return 4;
        }
        MessageBoxW(nullptr,
                    L"AMD HIP SDK не найден. BRO AI запустится на процессоре.\n\n"
                    L"Для автоматического ускорения на AMD установи совместимый AMD HIP SDK.",
                    L"BRO AI", MB_OK | MB_ICONINFORMATION);
        return launchCoreDirectly(targetExecutable, appDirectory);
    }

    std::wstring stagingError;
    if (!stageZludaRuntime(appDirectory, zludaDirectory, &stagingError)) {
        if (gpuSmokeTest) {
            MessageBoxW(nullptr,
                        (L"GPU-тест остановлен: не удалось подготовить ZLUDA runtime.\n\n" +
                         stagingError).c_str(),
                        L"BRO AI GPU test", MB_OK | MB_ICONERROR);
            return 5;
        }
        MessageBoxW(nullptr,
                    (L"Не удалось подготовить видеокарту. BRO AI запустится на процессоре.\n\n" +
                     stagingError).c_str(),
                    L"BRO AI", MB_OK | MB_ICONWARNING);
        return launchCoreDirectly(targetExecutable, appDirectory);
    }

    const fs::path hipBin = hipRoot / L"bin";
    const fs::path rocblasLibrary = hipBin / L"rocblas" / L"library";
    fs::path hipblasltLibrary = hipBin / L"hipblaslt" / L"library";
    const fs::path gfx1200Library = hipblasltLibrary / L"gfx1200";
    if (fs::is_directory(gfx1200Library)) hipblasltLibrary = gfx1200Library;

    setEnvironmentValue(L"ZLUDA_CC", L"8.6");
    setEnvironmentValue(L"TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", L"1");
    setEnvironmentValue(L"HIP_PATH", hipRoot.wstring());
    if (fs::is_directory(rocblasLibrary)) {
        setEnvironmentValue(L"ROCBLAS_TENSILE_LIBPATH", rocblasLibrary.wstring());
    }
    if (fs::is_directory(hipblasltLibrary)) {
        setEnvironmentValue(L"HIPBLASLT_TENSILE_LIBPATH", hipblasltLibrary.wstring());
    }

    prependPath({appDirectory, zludaDirectory, hipBin});

    PROCESS_INFORMATION processInfo{};
    const std::wstring commandLine =
        quoteArgument(zludaExecutable.wstring()) + L" -- " +
        quoteArgument(targetExecutable.wstring());

    if (!startProcess(zludaExecutable, commandLine, appDirectory, &processInfo)) {
        const DWORD code = GetLastError();
        if (gpuSmokeTest) {
            MessageBoxW(nullptr,
                        (L"Не удалось запустить GPU-тест через ZLUDA. CPU-подмена запрещена.\n\n"
                         L"Код Windows: " + std::to_wstring(code)).c_str(),
                        L"BRO AI GPU test", MB_OK | MB_ICONERROR);
            return 6;
        }
        MessageBoxW(nullptr,
                    (L"Не удалось запустить графический режим. BRO AI попробует CPU.\n\n"
                     L"Код Windows: " + std::to_wstring(code)).c_str(),
                    L"BRO AI", MB_OK | MB_ICONWARNING);
        return launchCoreDirectly(targetExecutable, appDirectory);
    }

    if (gpuSmokeTest) {
        const DWORD waitResult = WaitForSingleObject(processInfo.hProcess, 180000);
        DWORD exitCode = 1;
        const bool gotExitCode =
            waitResult == WAIT_OBJECT_0 &&
            GetExitCodeProcess(processInfo.hProcess, &exitCode);
        CloseHandle(processInfo.hThread);
        CloseHandle(processInfo.hProcess);
        if (!gotExitCode) {
            MessageBoxW(nullptr,
                        L"GPU-тест не завершился за 3 минуты или не вернул код результата. Проверь gpu_training_test.txt.",
                        L"BRO AI GPU test", MB_OK | MB_ICONWARNING);
            return 124;
        }
        return static_cast<int>(exitCode);
    }

    // Catch immediate ZLUDA startup failures. A running launcher is left alone;
    // the application itself performs the real forward/backward/AdamW GPU probe.
    const DWORD waitResult = WaitForSingleObject(processInfo.hProcess, 2500);
    DWORD exitCode = 0;
    const bool exitedWithError =
        waitResult == WAIT_OBJECT_0 &&
        GetExitCodeProcess(processInfo.hProcess, &exitCode) &&
        exitCode != 0;
    CloseHandle(processInfo.hThread);
    CloseHandle(processInfo.hProcess);

    if (exitedWithError) {
        MessageBoxW(nullptr,
                    L"Графический режим не запустился. BRO AI откроется на процессоре.",
                    L"BRO AI", MB_OK | MB_ICONWARNING);
        return launchCoreDirectly(targetExecutable, appDirectory);
    }

    return 0;
}

} // namespace

int WINAPI wWinMain(HINSTANCE, HINSTANCE, PWSTR commandLine, int) {
    const std::wstring arguments = commandLine ? commandLine : L"";
    const bool gpuSmokeTest =
        arguments.find(L"--gpu-smoke-test") != std::wstring::npos;
    return runLauncher(gpuSmokeTest);
}
