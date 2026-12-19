cmake_minimum_required(VERSION 3.13)

# CMake 4.x에서 오래된 최소 버전을 선언한 서브프로젝트(Pico-PIO-USB 등)가 에러 나는 것 방지
set(CMAKE_POLICY_VERSION_MINIMUM 3.5)

set(CMAKE_C_STANDARD 11)
set(CMAKE_CXX_STANDARD 17)
set(PICO_BOARD pico CACHE STRING "")

# -D 인자/환경변수에서 빈 값이 넘어와도 Windows 기본 설치 경로를 찾는다.
if (NOT PICO_SDK_PATH AND DEFINED ENV{PICO_SDK_PATH} AND NOT "$ENV{PICO_SDK_PATH}" STREQUAL "")
  file(TO_CMAKE_PATH "$ENV{PICO_SDK_PATH}" PICO_SDK_PATH)
endif()
if (NOT PICO_SDK_PATH AND DEFINED ENV{USERPROFILE})
  set(_pico_sdk_default "$ENV{USERPROFILE}/.pico-sdk/sdk/2.3.1")
  if (EXISTS "${_pico_sdk_default}/external/pico_sdk_import.cmake")
    # FORCE replaces a -DPICO_SDK_PATH= empty cache entry as well as the local variable.
    set(PICO_SDK_PATH "${_pico_sdk_default}" CACHE PATH "Path to the Raspberry Pi Pico SDK" FORCE)
  endif()
endif()
if (EXISTS "${PICO_SDK_PATH}/external/pico_sdk_import.cmake")
  set(PICO_SDK_PATH "${PICO_SDK_PATH}" CACHE PATH "Path to the Raspberry Pi Pico SDK" FORCE)
endif()
if (NOT EXISTS "${PICO_SDK_PATH}/external/pico_sdk_import.cmake")
  message(FATAL_ERROR "Pico SDK not found. Set PICO_SDK_PATH to the SDK root (for example: $ENV{USERPROFILE}/.pico-sdk/sdk/2.3.1).")
endif()
include(${PICO_SDK_PATH}/external/pico_sdk_import.cmake)

# README에 지정된 Windows 설치를 새 PowerShell에서도 자동으로 찾는다.
if (NOT PICO_TOOLCHAIN_PATH AND DEFINED ENV{PICO_TOOLCHAIN_PATH} AND NOT "$ENV{PICO_TOOLCHAIN_PATH}" STREQUAL "")
  file(TO_CMAKE_PATH "$ENV{PICO_TOOLCHAIN_PATH}" PICO_TOOLCHAIN_PATH)
endif()
if (NOT PICO_TOOLCHAIN_PATH AND DEFINED ENV{ProgramFiles})
  set(_pico_toolchain_default "$ENV{ProgramFiles}/Raspberry Pi/Pico SDK v1.5.1/gcc-arm-none-eabi")
  if (EXISTS "${_pico_toolchain_default}/bin/arm-none-eabi-gcc.exe")
    set(PICO_TOOLCHAIN_PATH "${_pico_toolchain_default}" CACHE PATH "Path to the Pico ARM toolchain" FORCE)
  endif()
endif()
if (EXISTS "${PICO_TOOLCHAIN_PATH}/bin/arm-none-eabi-gcc.exe")
  set(PICO_TOOLCHAIN_PATH "${PICO_TOOLCHAIN_PATH}" CACHE PATH "Path to the Pico ARM toolchain" FORCE)
endif()

set(TINYUSB_DIR "${PICO_SDK_PATH}/lib/tinyusb")
if (NOT PICO_PIO_USB_PATH AND DEFINED ENV{PICO_PIO_USB_PATH} AND NOT "$ENV{PICO_PIO_USB_PATH}" STREQUAL "")
  file(TO_CMAKE_PATH "$ENV{PICO_PIO_USB_PATH}" PICO_PIO_USB_PATH)
endif()
if (NOT EXISTS "${PICO_PIO_USB_PATH}/src/pio_usb.c" AND DEFINED ENV{USERPROFILE})
  set(_pio_usb_default "$ENV{USERPROFILE}/.pico-sdk/pico-pio-usb")
  if (EXISTS "${_pio_usb_default}/src/pio_usb.c")
    set(PICO_PIO_USB_PATH "${_pio_usb_default}")
  endif()
endif()
if (NOT EXISTS "${PICO_PIO_USB_PATH}/src/pio_usb.c")
  set(PICO_PIO_USB_PATH "${TINYUSB_DIR}/hw/mcu/raspberry_pi/Pico-PIO-USB")
endif()
if (EXISTS "${PICO_PIO_USB_PATH}/src/pio_usb.c")
  set(PICO_PIO_USB_PATH "${PICO_PIO_USB_PATH}" CACHE PATH "Path to Pico-PIO-USB" FORCE)
endif()
if (NOT EXISTS "${PICO_PIO_USB_PATH}/src/pio_usb.c")
  message(FATAL_ERROR "Pico-PIO-USB was not found. Set PICO_PIO_USB_PATH to its source directory.")
endif()

project(pico1_controller C CXX ASM)
pico_sdk_init()

add_executable(pico1_controller
  src/main.c
  src/tokenizer.c
  src/usb_kbd.c
  src/vocab_data.c
)

target_include_directories(pico1_controller PRIVATE
  ${CMAKE_CURRENT_LIST_DIR}/src
  ${CMAKE_CURRENT_LIST_DIR}/include
)

pico_enable_stdio_usb(pico1_controller 0)
pico_enable_stdio_uart(pico1_controller 0)

target_link_libraries(pico1_controller
  pico_stdlib pico_multicore hardware_spi hardware_uart hardware_clocks
  tinyusb_host tinyusb_pico_pio_usb)

pico_add_extra_outputs(pico1_controller)
