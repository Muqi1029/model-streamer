/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Muqi Li
 * SPDX-License-Identifier: Apache-2.0
 */

#include <aws/core/auth/AWSCredentialsProvider.h>
#include <aws/core/client/ClientConfiguration.h>
#include <aws/core/config/ConfigAndCredentialsCacheManager.h>
#include <aws/core/http/HttpClientFactory.h>
#include <aws/core/http/curl/CurlHttpClient.h>
#include <aws/core/http/standard/StandardHttpRequest.h>

#include <cctype>
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <string_view>

#include "s3/s3_init/s3_init.h"
#include "s3/fallback_http_client/fallback_http_client.h"

#include "utils/logging/logging.h"
#include "utils/env/env.h"
#include "utils/fd/fd.h"

namespace runai::llm::streamer::impl::s3
{

namespace
{

constexpr char AllocationTag[] = "RunaiS3Init";

// As the SDK's default factory does: a handler, because an ignored SIGPIPE is inherited across exec.
void swallow_signal(int /* signal */)
{
}

// The SDK's default HTTP client factory, except that a client created without a CA file or path first
// tries the configured one (AWS_CA_BUNDLE, then ca_bundle of the profile). The SDK builds the clients
// of its credential providers itself and gives them no CA file.
// TODO: remove once the pinned SDK applies AWS_CA_BUNDLE and ca_bundle to the clients it builds
// itself (https://github.com/aws/aws-sdk-cpp/issues/2920). Until then, compare with the SDK's
// DefaultHttpClientFactory when the SDK is upgraded.
struct CaHttpClientFactory : Aws::Http::HttpClientFactory
{
    CaHttpClientFactory(bool init_curl, bool install_sigpipe_handler) :
        _init_curl(init_curl),
        _install_sigpipe_handler(install_sigpipe_handler)
    {}

    std::shared_ptr<Aws::Http::HttpClient> CreateHttpClient(const Aws::Client::ClientConfiguration & config) const override
    {
        if (config.caFile.empty() && config.caPath.empty())
        {
            Aws::String ca_file;
            if (!utils::try_getenv("AWS_CA_BUNDLE", ca_file))
            {
                ca_file = Aws::Config::GetCachedConfigValue(Aws::Auth::GetConfigProfileName(), "ca_bundle");
            }
            if (!ca_file.empty() && utils::Fd::exists(ca_file))
            {
                // With the CA file first, then as without it: a request that works without the CA file
                // still works, whatever certificates the file holds.
                auto with_ca = config;
                with_ca.caFile = ca_file;
                return Aws::MakeShared<FallbackHttpClient>(
                    AllocationTag,
                    Aws::MakeShared<Aws::Http::CurlHttpClient>(AllocationTag, with_ca),
                    Aws::MakeShared<Aws::Http::CurlHttpClient>(AllocationTag, config));
            }
        }
        return Aws::MakeShared<Aws::Http::CurlHttpClient>(AllocationTag, config);
    }

    std::shared_ptr<Aws::Http::HttpRequest> CreateHttpRequest(
        const Aws::String & uri, Aws::Http::HttpMethod method, const Aws::IOStreamFactory & stream_factory) const override
    {
        return CreateHttpRequest(Aws::Http::URI(uri), method, stream_factory);
    }

    std::shared_ptr<Aws::Http::HttpRequest> CreateHttpRequest(
        const Aws::Http::URI & uri, Aws::Http::HttpMethod method, const Aws::IOStreamFactory & stream_factory) const override
    {
        auto request = Aws::MakeShared<Aws::Http::Standard::StandardHttpRequest>(AllocationTag, uri, method);
        request->SetResponseStreamFactory(stream_factory);
        return request;
    }

    void InitStaticState() override
    {
        if (_init_curl)
        {
            Aws::Http::CurlHttpClient::InitGlobalState();
        }
        if (_install_sigpipe_handler)
        {
            ::signal(SIGPIPE, swallow_signal);
        }
    }

    void CleanupStaticState() override
    {
        if (_init_curl)
        {
            Aws::Http::CurlHttpClient::CleanupGlobalState();
        }
    }

 private:
    const bool _init_curl;
    const bool _install_sigpipe_handler;
};

bool has_env(const char * name)
{
    const char * v = std::getenv(name);
    return v != nullptr && v[0] != '\0';
}

bool is_non_aws_endpoint(const char * endpoint)
{
    std::string url(endpoint);
    const auto first = url.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) return false;
    url = url.substr(first, url.find_last_not_of(" \t\r\n") - first + 1);
    const auto scheme = url.find("://");
    const auto delim = url.find_first_of("/?#");
    if (scheme == std::string::npos || (delim != std::string::npos && scheme > delim))
    {
        url.insert(0, "http://");
    }

    Aws::String host = Aws::Http::URI(url.c_str()).GetAuthority();
    while (!host.empty() && host.back() == '.') host.pop_back();
    if (host.empty()) return false;
    for (char & c : host) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));

    for (std::string_view suffix : {"amazonaws.com", "amazonaws.com.cn", "amazonaws.eu"})
    {
        if (host == suffix ||
            (host.size() > suffix.size() && host[host.size() - suffix.size() - 1] == '.' &&
             host.compare(host.size() - suffix.size(), suffix.size(), suffix.data(), suffix.size()) == 0))
        {
            return false;
        }
    }
    return true;
}

void maybe_disable_ec2_metadata()
{
    if (has_env("AWS_EC2_METADATA_DISABLED"))
    {
        return;
    }
    const char * ep = std::getenv("AWS_ENDPOINT_URL_S3");
    if (ep == nullptr || ep[0] == '\0')
    {
        ep = std::getenv("AWS_ENDPOINT_URL");
    }
    if (ep == nullptr || ep[0] == '\0' || !is_non_aws_endpoint(ep))
    {
        const char * unsigned_val = std::getenv("RUNAI_STREAMER_S3_UNSIGNED");
        const bool has_creds =
            (has_env("AWS_ACCESS_KEY_ID") && has_env("AWS_SECRET_ACCESS_KEY")) ||
            (has_env("AWS_WEB_IDENTITY_TOKEN_FILE") && has_env("AWS_ROLE_ARN")) ||
            has_env("AWS_CONTAINER_CREDENTIALS_RELATIVE_URI") ||
            has_env("AWS_CONTAINER_CREDENTIALS_FULL_URI") ||
            (unsigned_val != nullptr && std::strcmp(unsigned_val, "1") == 0);
        const bool has_region = has_creds && (
            has_env("AWS_REGION") || has_env("AWS_DEFAULT_REGION") ||
            !Aws::Config::GetCachedConfigValue(Aws::Auth::GetConfigProfileName(), "region").empty());
        if (!has_region)
        {
            return;
        }
    }
    ::setenv("AWS_EC2_METADATA_DISABLED", "true", 1);
    LOG(DEBUG) << "Automatically set AWS_EC2_METADATA_DISABLED=true";
}

} // namespace

S3Init::S3Init()
{
    options.httpOptions.installSigPipeHandler = true;
    auto trace_aws = utils::getenv<bool>("RUNAI_STREAMER_S3_TRACE", false);
    if (trace_aws)
    {
        // aws trace logs are written to a file
        options.loggingOptions.logLevel = Aws::Utils::Logging::LogLevel::Trace;
    }

    const bool init_curl = options.httpOptions.initAndCleanupCurl;
    const bool install_sigpipe_handler = options.httpOptions.installSigPipeHandler;
    options.httpOptions.httpClientFactory_create_fn = [init_curl, install_sigpipe_handler]()
    {
        return Aws::MakeShared<CaHttpClientFactory>(AllocationTag, init_curl, install_sigpipe_handler);
    };

    Aws::InitAPI(options);

    // Run after Aws::InitAPI so the SDK config cache is ready for profile region lookup, and before
    // any S3Client worker threads start because setenv is not thread-safe.
    maybe_disable_ec2_metadata();
}

S3Init::~S3Init()
{
    LOG(DEBUG) << "Shutting down s3";
    try
    {
        Aws::ShutdownAPI(options);
    }
    catch(const std::exception& e)
    {
        LOG(ERROR) << "Caught exception while shutting down";
    }
}

}; // namespace runai::llm::streamer::impl::s3