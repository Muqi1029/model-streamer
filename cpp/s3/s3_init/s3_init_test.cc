/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Muqi Li
 * SPDX-License-Identifier: Apache-2.0
 */

#include "s3/s3_init/s3_init.h"

#include <gtest/gtest.h>

#include <cstdlib>
#include <fstream>
#include <memory>
#include <string>

#include "utils/temp/env/env.h"
#include "utils/temp/file/file.h"

namespace runai::llm::streamer::impl::s3
{

namespace
{

struct CleanAwsEnv
{
    utils::temp::UnsetEnv imds_disabled{"AWS_EC2_METADATA_DISABLED"};
    utils::temp::UnsetEnv endpoint_s3{"AWS_ENDPOINT_URL_S3"};
    utils::temp::UnsetEnv endpoint{"AWS_ENDPOINT_URL"};
    utils::temp::UnsetEnv access_key{"AWS_ACCESS_KEY_ID"};
    utils::temp::UnsetEnv secret_key{"AWS_SECRET_ACCESS_KEY"};
    utils::temp::UnsetEnv web_identity_token{"AWS_WEB_IDENTITY_TOKEN_FILE"};
    utils::temp::UnsetEnv role_arn{"AWS_ROLE_ARN"};
    utils::temp::UnsetEnv container_rel_uri{"AWS_CONTAINER_CREDENTIALS_RELATIVE_URI"};
    utils::temp::UnsetEnv container_full_uri{"AWS_CONTAINER_CREDENTIALS_FULL_URI"};
    utils::temp::UnsetEnv region{"AWS_REGION"};
    utils::temp::UnsetEnv default_region{"AWS_DEFAULT_REGION"};
    utils::temp::UnsetEnv profile{"AWS_PROFILE"};
    utils::temp::UnsetEnv default_profile{"AWS_DEFAULT_PROFILE"};
    utils::temp::UnsetEnv unsigned_s3{"RUNAI_STREAMER_S3_UNSIGNED"};
    utils::temp::Env config_file{"AWS_CONFIG_FILE", std::string("/nonexistent")};
};

} // namespace

TEST(Creation, Sanity)
{
    CleanAwsEnv clean;
    std::unique_ptr<S3Init> init;
    EXPECT_NO_THROW(init = std::make_unique<S3Init>());
    EXPECT_EQ(std::getenv("AWS_EC2_METADATA_DISABLED"), nullptr);
}

TEST(Ec2Metadata, NonAwsEndpointDisablesImds)
{
    for (const char * ep : {"http://127.0.0.1:9000", "https://storage.googleapis.com",
                            "localhost:9000", "http://[::1]:9000", "https://notamazonaws.com"})
    {
        CleanAwsEnv clean;
        utils::temp::Env endpoint("AWS_ENDPOINT_URL", std::string(ep));
        S3Init init;
        EXPECT_STREQ(std::getenv("AWS_EC2_METADATA_DISABLED"), "true") << ep;
    }

    // AWS_ENDPOINT_URL_S3 takes precedence over AWS_ENDPOINT_URL; empty falls back.
    {
        CleanAwsEnv clean;
        utils::temp::Env s3_ep("AWS_ENDPOINT_URL_S3", std::string("https://s3-fips.us-gov-west-1.amazonaws.com"));
        utils::temp::Env ep("AWS_ENDPOINT_URL", std::string("http://127.0.0.1:9000"));
        S3Init init;
        EXPECT_EQ(std::getenv("AWS_EC2_METADATA_DISABLED"), nullptr);
    }
    {
        CleanAwsEnv clean;
        utils::temp::Env s3_ep("AWS_ENDPOINT_URL_S3", std::string(""));
        utils::temp::Env ep("AWS_ENDPOINT_URL", std::string("http://127.0.0.1:9000"));
        S3Init init;
        EXPECT_STREQ(std::getenv("AWS_EC2_METADATA_DISABLED"), "true");
    }
}

TEST(Ec2Metadata, AwsEndpointAloneKeepsImdsEnabled)
{
    for (const char * ep : {"https://s3.us-east-1.amazonaws.com",
                            "https://s3.cn-north-1.amazonaws.com.cn",
                            "https://s3.eusc-de-east-1.amazonaws.eu",
                            "http://",
                            "http://:9000"})
    {
        CleanAwsEnv clean;
        utils::temp::Env endpoint("AWS_ENDPOINT_URL_S3", std::string(ep));
        S3Init init;
        EXPECT_EQ(std::getenv("AWS_EC2_METADATA_DISABLED"), nullptr) << ep;
    }
}

TEST(Ec2Metadata, CredentialsAndRegionDisableImds)
{
    // Static keys without region keep IMDS enabled for region discovery.
    {
        CleanAwsEnv clean;
        utils::temp::Env key("AWS_ACCESS_KEY_ID", std::string("AKIA"));
        utils::temp::Env secret("AWS_SECRET_ACCESS_KEY", std::string("SECRET"));
        S3Init init;
        EXPECT_EQ(std::getenv("AWS_EC2_METADATA_DISABLED"), nullptr);
    }
    // Static keys + AWS_REGION.
    {
        CleanAwsEnv clean;
        utils::temp::Env key("AWS_ACCESS_KEY_ID", std::string("AKIA"));
        utils::temp::Env secret("AWS_SECRET_ACCESS_KEY", std::string("SECRET"));
        utils::temp::Env region("AWS_REGION", std::string("us-west-2"));
        S3Init init;
        EXPECT_STREQ(std::getenv("AWS_EC2_METADATA_DISABLED"), "true");
    }
    // IRSA + AWS_DEFAULT_REGION.
    {
        CleanAwsEnv clean;
        utils::temp::Env token("AWS_WEB_IDENTITY_TOKEN_FILE", std::string("/token"));
        utils::temp::Env role("AWS_ROLE_ARN", std::string("arn:aws:iam::123:role/r"));
        utils::temp::Env region("AWS_DEFAULT_REGION", std::string("us-east-1"));
        S3Init init;
        EXPECT_STREQ(std::getenv("AWS_EC2_METADATA_DISABLED"), "true");
    }
    // Container credentials + region.
    {
        CleanAwsEnv clean;
        utils::temp::Env uri("AWS_CONTAINER_CREDENTIALS_FULL_URI", std::string("http://169.254.170.23/v1/creds"));
        utils::temp::Env region("AWS_REGION", std::string("us-east-1"));
        S3Init init;
        EXPECT_STREQ(std::getenv("AWS_EC2_METADATA_DISABLED"), "true");
    }
    // Unsigned + profile region.
    {
        CleanAwsEnv clean;
        utils::temp::Dir dir;
        const std::string cfg = dir.path + "/config";
        std::ofstream(cfg) << "[profile custom]\nregion = eu-central-1\n";
        utils::temp::Env config_file("AWS_CONFIG_FILE", cfg);
        utils::temp::Env profile("AWS_PROFILE", std::string("custom"));
        utils::temp::Env unsigned_s3("RUNAI_STREAMER_S3_UNSIGNED", std::string("1"));
        S3Init init;
        EXPECT_STREQ(std::getenv("AWS_EC2_METADATA_DISABLED"), "true");
    }
}

TEST(Ec2Metadata, PreservesExplicitSetting)
{
    {
        CleanAwsEnv clean;
        utils::temp::Env explicit_false("AWS_EC2_METADATA_DISABLED", std::string("false"));
        utils::temp::Env endpoint("AWS_ENDPOINT_URL", std::string("http://127.0.0.1:9000"));
        S3Init init;
        EXPECT_STREQ(std::getenv("AWS_EC2_METADATA_DISABLED"), "false");
    }
    {
        CleanAwsEnv clean;
        utils::temp::Env empty_var("AWS_EC2_METADATA_DISABLED", std::string(""));
        utils::temp::Env endpoint("AWS_ENDPOINT_URL", std::string("http://127.0.0.1:9000"));
        S3Init init;
        EXPECT_STREQ(std::getenv("AWS_EC2_METADATA_DISABLED"), "true");
    }
}

}; // namespace runai::llm::streamer::impl::s3
