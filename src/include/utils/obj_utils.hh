/*
 * Copyright © Advanced Micro Devices, Inc., or its affiliates.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 * 1. Redistributions of source code must retain the above copyright notice,
 *    this list of conditions and the following disclaimer.
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 *    this list of conditions and the following disclaimer in the documentation
 *    and/or other materials provided with the distribution.
 * 3. Neither the name of the copyright holder nor the names of its contributors
 *    may be used to endorse or promote products derived from this software
 *    without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 * ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
 * LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
 * CONSEQUENTIAL DAMAGES ( INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
 * SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
 * INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
 * CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
 * ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
 * POSSIBILITY OF SUCH DAMAGE.
 *
 */

#pragma once

#include <cassert>
#include <type_traits>

namespace dlp::utils {

template<typename T>
struct objStateRestoreGuard
{
    static_assert(std::is_copy_constructible_v<T>
                      && std::is_copy_assignable_v<T>
                      && std::is_default_constructible_v<T>,
                  "T must be copy constructible and copy assignable and "
                  "default constructible");

    objStateRestoreGuard(T* actualObj)
        : actualObj(actualObj)
        , savedState(actualObj ? *actualObj : T())
    {
    }

    ~objStateRestoreGuard()
    {
        if (actualObj != nullptr) {
            *actualObj = savedState;
        }
    }

    objStateRestoreGuard(const objStateRestoreGuard&)            = delete;
    objStateRestoreGuard& operator=(const objStateRestoreGuard&) = delete;
    objStateRestoreGuard(objStateRestoreGuard&&)                 = delete;
    objStateRestoreGuard& operator=(objStateRestoreGuard&&)      = delete;

  private:
    T* actualObj;
    T  savedState;
};

} // namespace dlp::utils
